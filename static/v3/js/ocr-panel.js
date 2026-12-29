/* 截屏与图译纯 UI 面板（方案 A 清爽双栏：左原图预览 + 右 RapidOCR / 本地 NMT 极速结果，无旧预处理预设抽屉）。
 * 严守纯展示边界：零 innerHTML、不发起网络请求、不读写剪贴板或存储，所有动作经 hooks 回调通知业务层。
 */
(function (V3) {
  "use strict";

  var OCR_MODES = [
    { id: "translate", label: "识别并翻译" },
    { id: "raw", label: "仅提取文字" }
  ];

  function call(hooks, name, payload) {
    var fn = hooks && hooks[name];
    if (typeof fn !== "function") return undefined;
    var res = fn(payload);
    if (res && typeof res.then === "function") res.then(undefined, function () {});
    return res;
  }

  function getOcrState(st) {
    return (st && st.ocr) || {};
  }

  function getOcrMode(st) {
    return getOcrState(st).mode === "raw" ? "raw" : "translate";
  }

  function getOcrLangPair(st) {
    return getOcrState(st).lang_pair || (st && st.translate_lang_pair) || "zh-en";
  }

  function lineCountOf(text) {
    var s = String(text || "").trim();
    if (!s) return 0;
    return s.split(/\r?\n/).filter(function (l) { return l.trim().length > 0; }).length;
  }

  function emptyOcrResetPatch(extra) {
    return Object.assign({
      phase: "empty",
      fileName: "",
      previewUrl: "",
      imageWidth: null,
      imageHeight: null,
      source_lang: null,
      target_lang: null,
      direction_mode: null,
      ocr_text: "",
      text: "",
      elapsedMs: null,
      error: null,
      message: "",
      details: null,
      copyStatus: null,
      copyKind: null
    }, extra || {});
  }

  /* ---------- 1. 持久顶栏动作（单一主按钮「重新识别」） ---------- */
  function createHeadActions(cb) {
    var fileInput = V3.dom.el("input", {
      type: "file",
      accept: "image/*",
      hidden: true,
      "aria-label": "选择要识别的图片文件",
      dataset: { role: "ocr-file-input" }
    });
    fileInput.addEventListener("change", function () {
      var file = fileInput.files && fileInput.files[0];
      if (file) cb.onFilePicked(file);
      fileInput.value = "";
    });

    var pickBtn = V3.dom.el("button", {
      type: "button",
      className: "btn",
      dataset: { role: "ocr-head-pick" },
      onClick: function () { fileInput.click(); }
    }, [V3.dom.icon("upload", "ic ic-sm"), document.createTextNode("选择图片")]);

    var runLabel = document.createTextNode("重新识别");
    var runBtn = V3.dom.el("button", {
      type: "button",
      className: "btn primary",
      disabled: true,
      dataset: { role: "ocr-run" },
      onClick: function () { cb.onSubmit(); }
    }, [V3.dom.icon("zap", "ic ic-sm"), runLabel]);

    var el = V3.dom.el("div", {
      className: "studio-actions",
      dataset: { role: "ocr-head-actions" }
    }, [pickBtn, runBtn]);

    return {
      el: el,
      fileInput: fileInput,
      triggerPick: function () { fileInput.click(); },
      sync: function (hasFile, loading) {
        pickBtn.disabled = loading;
        runBtn.disabled = !hasFile || loading;
        runLabel.nodeValue = loading ? "识别中…" : "重新识别";
      }
    };
  }

  /* ---------- 2. 左栏原图预览与拖放盒 ---------- */
  function createPreviewBox(fileInput, cb) {
    var naturalDimsText = "";

    var clearBtn = V3.dom.el("button", {
      type: "button",
      className: "btn btn-sm",
      disabled: true,
      dataset: { role: "ocr-clear" },
      text: "清空",
      onClick: function () { cb.onClear(); }
    });

    var origImgEl = V3.dom.el("img", {
      alt: "待识别原图",
      dataset: { role: "ocr-orig-img" },
      hidden: true
    });
    var fileLabelEl = V3.dom.el("span", {
      className: "mono",
      dataset: { role: "ocr-file-label" },
      text: "尚未加载图片"
    });

    origImgEl.addEventListener("load", function () {
      if (origImgEl.naturalWidth > 0 && origImgEl.naturalHeight > 0) {
        naturalDimsText = origImgEl.naturalWidth + " × " + origImgEl.naturalHeight;
        var oc = getOcrState(cb.getState());
        var name = oc.fileName || "剪贴板截图";
        fileLabelEl.textContent = name + " · " + naturalDimsText;
      }
    });

    var canvasFrameEl = V3.dom.el("div", {
      className: "ocr-canvas-frame",
      dataset: { role: "ocr-canvas-wrap" },
      hidden: true
    }, [origImgEl]);

    var dropzoneEl = V3.dom.el("div", {
      className: "ocr-dropzone",
      tabindex: "0",
      role: "button",
      "aria-label": "点击选择图片，或拖入图片、按 Ctrl+V 粘贴截图",
      dataset: { role: "ocr-dropzone" },
      onClick: function () { cb.onPick(); },
      onKeyDown: function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          cb.onPick();
        }
      }
    }, [
      V3.dom.icon("image"),
      V3.dom.el("div", { className: "ocr-dropzone-title", text: "点击选择图片 · 拖拽图片到此 · Ctrl+V 粘贴截图" }),
      V3.dom.el("div", { className: "ocr-dropzone-sub", text: "常驻内存 RapidOCR 直识中英混排，配合本地 CTranslate2 NMT 准秒翻，无需预处理调参。" })
    ]);

    var stageEl = V3.dom.el("div", { className: "ocr-stage-clean" }, [canvasFrameEl, dropzoneEl]);

    var boxEl = V3.dom.el("div", {
      className: "studio-box",
      id: "ocr-left-box"
    }, [
      V3.dom.el("div", { className: "box-head" }, [
        V3.dom.el("span", { text: "待识别图片" }),
        V3.dom.el("div", { className: "box-head-controls" }, [clearBtn])
      ]),
      fileInput,
      stageEl,
      V3.dom.el("div", { className: "box-foot" }, [
        fileLabelEl,
        V3.dom.el("span", { className: "badge ok", text: "RapidOCR 常驻免调参" })
      ])
    ]);

    boxEl.addEventListener("dragover", function (ev) {
      ev.preventDefault();
      boxEl.classList.add("drag-over");
      dropzoneEl.classList.add("drag-over");
    });
    boxEl.addEventListener("dragleave", function (ev) {
      if (!boxEl.contains(ev.relatedTarget)) {
        boxEl.classList.remove("drag-over");
        dropzoneEl.classList.remove("drag-over");
      }
    });
    boxEl.addEventListener("drop", function (ev) {
      ev.preventDefault();
      boxEl.classList.remove("drag-over");
      dropzoneEl.classList.remove("drag-over");
      var img = V3.dom.extractImageFile(ev.dataTransfer);
      if (img) cb.onDropImage(img);
    });

    function render(state, hasFile) {
      var oc = getOcrState(state);
      var url = oc.previewUrl || "";
      var hasPreview = !!url;
      var loading = oc.phase === "loading";

      canvasFrameEl.hidden = !hasPreview;
      dropzoneEl.hidden = hasPreview;
      if (hasPreview) {
        origImgEl.hidden = false;
        if (origImgEl.getAttribute("src") !== url) {
          naturalDimsText = "";
          origImgEl.setAttribute("src", url);
        }
      } else {
        origImgEl.hidden = true;
        origImgEl.removeAttribute("src");
        naturalDimsText = "";
      }

      clearBtn.disabled = (!hasFile && !hasPreview) || loading;

      if (hasPreview || hasFile) {
        var name = oc.fileName || "剪贴板截图";
        var dims = (oc.imageWidth && oc.imageHeight)
          ? (oc.imageWidth + " × " + oc.imageHeight)
          : naturalDimsText;
        fileLabelEl.textContent = dims ? (name + " · " + dims) : name;
      } else {
        fileLabelEl.textContent = "尚未加载图片";
      }
    }

    return {
      el: boxEl,
      render: render,
      resetCache: function () { naturalDimsText = ""; }
    };
  }

  /* ---------- 3. 右栏识别与极速译文输出 ---------- */
  function createOutputBox(cb) {
    var modeButtons = {};
    var modeSegEl = V3.dom.el("div", {
      className: "cap-seg",
      role: "group",
      "aria-label": "图译输出模式",
      dataset: { role: "ocr-mode-seg" }
    });
    OCR_MODES.forEach(function (item) {
      var btn = V3.dom.el("button", {
        type: "button",
        className: item.id === "translate" ? "on" : "",
        dataset: { ocrMode: item.id },
        "aria-pressed": String(item.id === "translate"),
        text: item.label,
        onClick: function () { cb.onChangeMode(item.id); }
      });
      modeButtons[item.id] = btn;
      modeSegEl.appendChild(btn);
    });

    var dirBadgeEl = V3.dom.el("span", {
      className: "badge",
      dataset: { role: "ocr-dir-badge" },
      text: "待识别"
    });

    var bodyEl = V3.dom.el("div", {
      className: "box-body",
      dataset: { role: "ocr-output" }
    });
    var metaEl = V3.dom.el("span", {
      className: "mono",
      dataset: { role: "ocr-out-meta" },
      text: "RapidOCR 常驻 · 本地 NMT 离线"
    });
    var copyFeedbackEl = V3.dom.el("span", {
      className: "saved",
      dataset: { role: "ocr-copy-feedback" },
      hidden: true
    });
    var copyRawBtn = V3.dom.el("button", {
      type: "button",
      className: "btn btn-sm",
      disabled: true,
      dataset: { role: "copy-ocr" },
      text: "复制原文",
      onClick: function () { cb.onCopy("ocr"); }
    });
    var copyTransBtn = V3.dom.el("button", {
      type: "button",
      className: "btn primary btn-sm",
      disabled: true,
      dataset: { role: "copy-ocr-translation" },
      onClick: function () { cb.onCopy("ocr_translation"); }
    }, [V3.dom.icon("copy", "ic ic-sm"), document.createTextNode("复制译文")]);

    var boxEl = V3.dom.el("div", { className: "studio-box" }, [
      V3.dom.el("div", { className: "box-head" }, [
        V3.dom.el("span", { text: "识别与极速译文" }),
        V3.dom.el("div", { className: "box-head-controls" }, [modeSegEl, dirBadgeEl])
      ]),
      bodyEl,
      V3.dom.el("div", { className: "box-foot" }, [
        metaEl,
        V3.dom.el("div", { className: "box-foot-right" }, [
          copyFeedbackEl,
          copyRawBtn,
          copyTransBtn
        ])
      ])
    ]);

    function render(state, hasFile) {
      var oc = getOcrState(state);
      var mode = getOcrMode(state);
      var phase = oc.phase || "empty";
      var showTrans = mode === "translate";

      OCR_MODES.forEach(function (item) {
        var on = item.id === mode;
        var btn = modeButtons[item.id];
        btn.className = on ? "on" : "";
        btn.setAttribute("aria-pressed", String(on));
        btn.disabled = phase === "loading";
      });

      V3.dom.empty(bodyEl);

      var rawText = oc.ocr_text || (mode === "raw" ? (oc.text || "") : "");
      var transText = showTrans ? (oc.text || "") : "";
      var dirLabel = (oc.source_lang && oc.target_lang)
        ? V3.labels.directionLabel(oc.source_lang, oc.target_lang)
        : "";

      if (phase === "loading") {
        dirBadgeEl.className = "badge accent";
        dirBadgeEl.textContent = "处理中";
        var loadText = showTrans
          ? "RapidOCR 识别文字 → 本地 NMT 极速翻译中…"
          : "RapidOCR 正在提取图片文字…";
        bodyEl.appendChild(V3.dom.el("div", {
          className: "box-loading",
          role: "status",
          "aria-live": "polite"
        }, [
          document.createTextNode(loadText),
          V3.dom.el("div", { className: "progress indeterminate", "aria-hidden": "true" }, [V3.dom.el("i")])
        ]));
        metaEl.textContent = "本地离线管线执行中";
      } else if (phase === "error") {
        dirBadgeEl.className = "badge danger";
        dirBadgeEl.textContent = "出错";
        var errMsg = V3.labels.formatUiError(oc.error, oc.message, oc.details, "文字识别或翻译失败");
        var errChildren = [
          V3.dom.icon("alert"),
          V3.dom.el("span", { text: errMsg })
        ];
        if (hasFile) {
          errChildren.push(V3.dom.el("button", {
            type: "button",
            className: "btn btn-sm",
            dataset: { role: "ocr-retry" },
            text: "重试",
            onClick: function () { cb.onRetry(); }
          }));
        }
        bodyEl.appendChild(V3.dom.el("div", {
          className: "box-error",
          role: "alert"
        }, errChildren));
        metaEl.textContent = oc.error ? ("错误码: " + oc.error) : "处理失败";
      } else if (phase === "result") {
        var elapsed = (typeof oc.elapsedMs === "number" && isFinite(oc.elapsedMs)) ? Math.round(oc.elapsedMs) : null;
        var lines = lineCountOf(rawText);
        if (showTrans) {
          dirBadgeEl.className = "badge accent";
          dirBadgeEl.textContent = dirLabel || "中 ⇄ 英";
        } else {
          dirBadgeEl.className = "badge ok";
          dirBadgeEl.textContent = "纯文本提取";
        }

        var chips = [
          V3.dom.el("span", { className: "perf-chip", text: "RapidOCR · 常驻" }),
          V3.dom.el("span", {
            className: "perf-chip",
            text: showTrans ? "CTranslate2 本地 NMT" : "仅 OCR · 免翻译"
          })
        ];
        var totalText = elapsed != null ? ("总耗时 " + elapsed + "ms") : "本地离线";
        bodyEl.appendChild(V3.dom.el("div", {
          className: "perf-strip",
          dataset: { role: "ocr-perf-strip" }
        }, [
          V3.dom.el("div", { className: "perf-strip-left" }, chips),
          V3.dom.el("span", { className: "perf-total", text: totalText })
        ]));

        if (showTrans) {
          bodyEl.appendChild(V3.dom.el("div", {
            className: "studio-result-text",
            dataset: { role: "ocr-translation-text" },
            text: transText || "（无译文输出）"
          }));
          if (rawText) {
            var lineBadge = lines > 0 ? ("（" + lines + " 行）") : "";
            bodyEl.appendChild(V3.dom.el("div", {
              className: "studio-sub-block",
              dataset: { role: "ocr-origin-block" }
            }, [
              V3.dom.el("div", { className: "studio-sub-head" }, [
                V3.dom.el("span", { text: "RapidOCR 识别原文" + lineBadge }),
                V3.dom.el("span", { className: "mono", text: "ONNX 常驻" })
              ]),
              V3.dom.el("div", {
                className: "ocr-raw-mono",
                dataset: { role: "ocr-raw-text" },
                text: rawText
              })
            ]));
          }
        } else {
          bodyEl.appendChild(V3.dom.el("div", {
            className: "studio-result-text ocr-raw-mono",
            dataset: { role: "ocr-raw-text" },
            text: rawText || "（未提取到文字）"
          }));
        }

        var metaBits = [showTrans ? "RapidOCR + 本地 NMT" : "RapidOCR"];
        if (dirLabel && showTrans) metaBits.push(dirLabel);
        if (elapsed != null) metaBits.push(elapsed + "ms");
        else if (lines > 0) metaBits.push(lines + " 行");
        metaEl.textContent = metaBits.join(" · ");
      } else {
        dirBadgeEl.className = "badge";
        dirBadgeEl.textContent = "待识别";
        var emptyMsg = state.connection === "disconnected"
          ? "尚未连接本地服务。拖入图片、选择文件或按 Ctrl+V 粘贴截图即可触发识别。"
          : "拖入图片、选择文件或按 Ctrl+V 粘贴截图，常驻 RapidOCR 将直接提取文字" + (showTrans ? "并经本地轻量 NMT 极速翻译。" : "。");
        bodyEl.appendChild(V3.dom.el("div", { className: "box-empty", text: emptyMsg }));
        metaEl.textContent = "RapidOCR 常驻 · 本地 NMT 离线";
      }

      var copied = phase === "result"
        ? (oc.copyStatus || ((state.copyKind === "ocr" || state.copyKind === "ocr_translation") ? state.copyStatus : ""))
        : "";
      if (copied) {
        copyFeedbackEl.hidden = false;
        copyFeedbackEl.textContent = copied;
      } else {
        copyFeedbackEl.hidden = true;
        copyFeedbackEl.textContent = "";
      }

      copyRawBtn.disabled = phase !== "result" || !rawText;
      copyTransBtn.hidden = !showTrans;
      copyTransBtn.disabled = phase !== "result" || !transText;
    }

    return {
      el: boxEl,
      render: render
    };
  }

  /* ---------- 4. 面板装配 ---------- */
  function createOcrPanel(container, opts) {
    opts = opts || {};
    var getState = typeof opts.getState === "function" ? opts.getState : function () { return {}; };
    var patchState = typeof opts.patchState === "function" ? opts.patchState : function () {};
    var hooks = opts.hooks || {};

    var currentFile = null;
    var ownedPreviewUrl = "";

    function releasePreviewUrl() {
      if (ownedPreviewUrl && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
        try { URL.revokeObjectURL(ownedPreviewUrl); } catch (err) {}
      }
      ownedPreviewUrl = "";
    }

    function submitOcr(overrideMode) {
      if (!currentFile) return;
      var st = getState();
      var mode = overrideMode === "raw" || overrideMode === "translate" ? overrideMode : getOcrMode(st);
      var payload = {
        file: currentFile,
        mode: mode,
        panel: "ocr"
      };
      if (mode === "translate") {
        payload.lang_pair = getOcrLangPair(st);
      }
      call(hooks, "onSubmitImage", payload);
    }

    function handleImageFile(file) {
      if (!file) return;
      currentFile = file;
      releasePreviewUrl();
      if (typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
        try { ownedPreviewUrl = URL.createObjectURL(file); } catch (err) { ownedPreviewUrl = ""; }
      }
      patchState({
        copyStatus: null,
        copyKind: null,
        ocr: emptyOcrResetPatch({
          fileName: file.name || "剪贴板截图",
          previewUrl: ownedPreviewUrl
        })
      });
      submitOcr();
    }

    function clearOcrImage() {
      currentFile = null;
      releasePreviewUrl();
      patchState({
        copyStatus: null,
        copyKind: null,
        ocr: emptyOcrResetPatch()
      });
      call(hooks, "onClearOcr");
    }

    var headActions = createHeadActions({
      onFilePicked: handleImageFile,
      onSubmit: function () { submitOcr(); }
    });

    var previewBox = createPreviewBox(headActions.fileInput, {
      getState: getState,
      onPick: headActions.triggerPick,
      onClear: clearOcrImage,
      onDropImage: handleImageFile
    });

    var outputBox = createOutputBox({
      onChangeMode: function (nextMode) {
        var st = getState();
        if (getOcrMode(st) === nextMode) return;
        patchState({ ocr: { mode: nextMode } });
        if (currentFile && getOcrState(st).phase !== "loading") {
          submitOcr(nextMode);
        }
      },
      onRetry: function () { submitOcr(); },
      onCopy: function (kind) {
        var st = getState();
        var oc = getOcrState(st);
        if (kind === "ocr_translation") {
          if (oc.text) call(hooks, "onCopy", { text: oc.text, kind: "ocr_translation" });
          return;
        }
        var rawText = oc.ocr_text || (getOcrMode(st) === "raw" ? oc.text : "") || "";
        if (rawText) call(hooks, "onCopy", { text: rawText, kind: "ocr" });
      }
    });

    V3.dom.empty(container);
    container.appendChild(V3.dom.el("div", { className: "studio-split" }, [previewBox.el, outputBox.el]));

    function render(state) {
      state = state || {};
      var oc = getOcrState(state);
      if (ownedPreviewUrl && oc.previewUrl !== ownedPreviewUrl) {
        releasePreviewUrl();
      }
      headActions.sync(!!currentFile, oc.phase === "loading");
      previewBox.render(state, !!currentFile);
      outputBox.render(state, !!currentFile);
    }

    function destroy() {
      currentFile = null;
      releasePreviewUrl();
      previewBox.resetCache();
    }

    return {
      headActionsEl: headActions.el,
      handleImageFile: handleImageFile,
      render: render,
      destroy: destroy
    };
  }

  V3.ocrPanel = { create: createOcrPanel };
})(window.V3 = window.V3 || {});
