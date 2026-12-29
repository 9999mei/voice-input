"""跨平台桌面适配层统一协议与数据模型（Logic 层，无业务规则与 UI 依赖）。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from _contracts import SetupCapability
from _hotkey import HotkeyBindings

OsName = Literal["linux", "windows", "macos"]
VirtualRect = tuple[int, int, int, int]


@dataclass(frozen=True)
class ScreenCapture:
    """整屏（含多显示器虚拟桌面）抓屏快照：`virtual_rect` 为 `(left, top, width, height)`。

    - 内存直切路径（`mss`）：填充 `raw_bgra` 与 `pixel_size=(w, h)`，`png_bytes=b""`（零全屏 PNG 编解码）；
    - 原生文件兜底路径（Wayland Portal / macOS `screencapture`）：填充 `png_bytes` 与 `pixel_size=(w, h)`。
    """

    virtual_rect: VirtualRect
    pixel_size: tuple[int, int] = (0, 0)
    raw_bgra: bytes = b""
    png_bytes: bytes = b""

    @property
    def has_image(self) -> bool:
        return bool(self.raw_bgra) or bool(self.png_bytes)


@dataclass(frozen=True)
class FocusTarget:
    """焦点窗口快照。`focus_id` 为空串代表当前会话无法精确读取窗口句柄（如纯原生 Wayland）。"""

    focus_id: str
    app_id: str
    is_terminal: bool
    is_self: bool


@dataclass(frozen=True)
class PasteResult:
    """文本注入/粘贴结果。

    - `ok=True`：已证明文本送达输入法或粘贴热键完整发出（对应 `complete`）。
    - `ok=False, uncertain=False`：已证明未发生任何输出（如自窗口拦截、焦点变化或剪贴板写失败，对应 `none`）。
    - `ok=False, uncertain=True`：按键发送途中异常，不能证明未输出（对应 `partial_or_unknown`）。
    """

    ok: bool
    method: str
    detail: str
    uncertain: bool = False

    @property
    def ack_result(self) -> Literal["complete", "none", "partial_or_unknown"]:
        if self.ok:
            return "complete"
        if self.uncertain:
            return "partial_or_unknown"
        return "none"


@dataclass(frozen=True)
class HotkeyCallbacks:
    on_voice_start: Callable[[], bool]
    on_voice_stop: Callable[[], None]
    on_screenshot: Callable[[], None]
    on_ocr: Callable[[], None] = lambda: None
    on_repeat: Callable[[], None] = lambda: None
    on_annotate: Callable[[], None] = lambda: None
    overlay_active: Callable[[], bool] = lambda: False
    close_overlay: Callable[[], bool] = lambda: False


@runtime_checkable
class HotkeyRig(Protocol):
    backend_name: str

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def reset_voice(self) -> None: ...


@runtime_checkable
class PlatformAdapter(Protocol):
    os_name: OsName
    session_type: str

    def capture_screen(self) -> ScreenCapture: ...

    def current_focus(self) -> FocusTarget: ...

    def read_clipboard_text(self) -> str: ...

    def write_clipboard_text(self, text: str) -> str | None: ...

    def write_clipboard_png(self, png: bytes) -> str | None: ...

    def inject_text(
        self,
        text: str,
        *,
        target: FocusTarget | None = None,
        terminal: bool | None = None,
    ) -> PasteResult: ...

    def create_hotkey_rig(
        self,
        bindings: HotkeyBindings,
        *,
        on_voice_start: Callable[[], bool],
        on_voice_stop: Callable[[], None],
        on_screenshot: Callable[[], None],
        on_ocr: Callable[[], None] = ...,
        on_repeat: Callable[[], None] = ...,
        on_annotate: Callable[[], None] = ...,
        overlay_active: Callable[[], bool] = ...,
        close_overlay: Callable[[], bool] = ...,
        on_error: Callable[[str | None], None],
    ) -> HotkeyRig: ...

    def capabilities(self) -> list[SetupCapability]: ...

    def configure_autostart(self, *, enabled: bool, command: Sequence[str]) -> None:
        """当前用户登录后自动运行 command（开 → 写入/覆盖；关 → 删除）。三端同一签名。"""
        ...

    def play_beep(
        self,
        freq: float = 440,
        duration: float = 0.1,
        volume: float = 0.3,
    ) -> None: ...

    def close(self) -> None: ...


def capture_screen_mss(mss_factory=None) -> ScreenCapture:
    """使用 `mss` 截取全虚拟桌面（`sct.monitors[0]`）直接保留内存 BGRA 像素缓冲，消除全屏 PNG 重复编解码。

    当 `sct.monitors` 缺失、尺寸非法或 BGRA 缓冲为空/长度不符时显式抛 `RuntimeError`。
    """
    import mss

    factory = mss.mss if mss_factory is None else mss_factory
    with factory() as sct:
        monitors = getattr(sct, "monitors", None)
        mon = monitors[0] if monitors else None
        if not isinstance(mon, dict):
            raise RuntimeError("mss 未返回有效虚拟桌面监视器 monitors[0]")
        mon_left = int(mon.get("left", 0) or 0)
        mon_top = int(mon.get("top", 0) or 0)
        mon_w = int(mon.get("width", 0) or 0)
        mon_h = int(mon.get("height", 0) or 0)
        if mon_w <= 0 or mon_h <= 0:
            raise RuntimeError(f"mss monitors[0] 尺寸非法: {mon!r}")
        box = {"left": mon_left, "top": mon_top, "width": mon_w, "height": mon_h}
        shot = sct.grab(box)
        size = getattr(shot, "size", None)
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise RuntimeError(f"mss 全屏截图尺寸非法: {size!r}")
        img_w, img_h = int(size[0]), int(size[1])
        if img_w <= 0 or img_h <= 0:
            raise RuntimeError(f"mss 全屏截图尺寸非法: {(img_w, img_h)!r}")
        raw_bgra = bytes(getattr(shot, "bgra", b"") or b"")
        expected = img_w * img_h * 4
        if len(raw_bgra) != expected:
            raise RuntimeError(f"mss 全屏截图 BGRA 缓冲异常（收到 {len(raw_bgra)} 字节，期望 {expected} 字节）")
        return ScreenCapture(
            virtual_rect=(mon_left, mon_top, mon_w, mon_h),
            pixel_size=(img_w, img_h),
            raw_bgra=raw_bgra,
        )


def _compute_crop_box(
    img_w: int,
    img_h: int,
    virtual_rect: VirtualRect,
    region: VirtualRect,
) -> tuple[int, int, int, int]:
    vx, vy, vw, vh = (int(v) for v in virtual_rect)
    rx, ry, rw, rh = (int(v) for v in region)
    if vw <= 0 or vh <= 0:
        raise ValueError(f"virtual_rect 宽高必须大于 0，收到 {virtual_rect!r}")
    if rw <= 0 or rh <= 0:
        raise ValueError(f"region 宽高必须大于 0，收到 {region!r}")
    if img_w <= 0 or img_h <= 0:
        raise RuntimeError(f"截图图像尺寸非法: {(img_w, img_h)!r}")
    scale_x = img_w / float(vw)
    scale_y = img_h / float(vh)
    lx0 = rx - vx
    ly0 = ry - vy
    px0 = max(0, min(img_w - 1, int(round(lx0 * scale_x))))
    py0 = max(0, min(img_h - 1, int(round(ly0 * scale_y))))
    px1 = max(px0 + 1, min(img_w, int(round((lx0 + rw) * scale_x))))
    py1 = max(py0 + 1, min(img_h, int(round((ly0 + rh) * scale_y))))
    return px0, py0, px1, py1


def crop_capture_region(
    capture: ScreenCapture,
    virtual_rect: VirtualRect,
    region: VirtualRect,
) -> bytes:
    """按逻辑虚拟桌面矩形与物理像素尺寸比例，从 `ScreenCapture`（内存 BGRA 优先，回退 PNG）精确裁切选区并编码为 PNG。"""
    import io

    from PIL import Image

    if not isinstance(capture, ScreenCapture) or not capture.has_image:
        raise ValueError("待裁切截图不能为空")

    if capture.raw_bgra:
        img_w, img_h = (int(v) for v in capture.pixel_size)
        expected = img_w * img_h * 4
        if img_w <= 0 or img_h <= 0 or len(capture.raw_bgra) != expected:
            raise ValueError(
                f"BGRA 截图尺寸与字节数不匹配：pixel_size={capture.pixel_size!r}, bytes={len(capture.raw_bgra)}"
            )
        box = _compute_crop_box(img_w, img_h, virtual_rect, region)
        px0, py0, px1, py1 = box
        cw, ch = px1 - px0, py1 - py0
        # 直接按行切片选区 BGRA 字节再转 RGB，避免把整张 4K 画面解码为 RGB 后再裁切
        stride = img_w * 4
        row_start, row_end = px0 * 4, px1 * 4
        mv = memoryview(capture.raw_bgra)
        region_bgra = b"".join(mv[y * stride + row_start : y * stride + row_end] for y in range(py0, py1))
        cropped = Image.frombuffer("RGB", (cw, ch), region_bgra, "raw", "BGRX", 0, 1)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        out = buf.getvalue()
        if not out:
            raise RuntimeError("裁切区域编码 PNG 返回空字节")
        return out

    with Image.open(io.BytesIO(capture.png_bytes)) as img:
        img_w, img_h = img.size
        box = _compute_crop_box(img_w, img_h, virtual_rect, region)
        cropped = img.crop(box)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        out = buf.getvalue()
        if not out:
            raise RuntimeError("裁切区域编码 PNG 返回空字节")
        return out
