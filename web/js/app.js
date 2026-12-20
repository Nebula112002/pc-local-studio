const $ = (id) => document.getElementById(id);

const MODE_LABELS = {
  txt2img: "Generate image",
  img2img: "Transform image",
  txt2video: "Generate video",
  img2video: "Animate image",
};

const APPLIED_STORAGE_KEY = "localStudio.appliedSettings";

const state = {
  backend: null,
  polling: null,
  progressPolling: null,
  lockedSeed: null,
  galleryItems: [],
  mode: "txt2img",
  sourceImageB64: null,
  applied: null,
  zImageSamplingActive: false,
  checkpointSampling: { steps: 28, cfg_scale: 7, sampler: "euler", scheduler: "normal" },
};

const els = {
  backendStatus: $("backendStatus"),
  modeTabs: $("modeTabs"),
  modelSelect: $("modelSelect"),
  videoModelSelect: $("videoModelSelect"),
  videoModelField: $("videoModelField"),
  checkpointField: $("checkpointField"),
  sourceImageSection: $("sourceImageSection"),
  sourceImageInput: $("sourceImageInput"),
  dropzone: $("dropzone"),
  dropzoneEmpty: $("dropzoneEmpty"),
  sourcePreview: $("sourcePreview"),
  clearSourceBtn: $("clearSourceBtn"),
  similaritySection: $("similaritySection"),
  similarity: $("similarity"),
  similarityLabel: $("similarityLabel"),
  keepFace: $("keepFace"),
  keepFaceField: $("keepFaceField"),
  keepFaceHint: $("keepFaceHint"),
  nsfwToggle: $("nsfwToggle"),
  nsfwField: $("nsfwField"),
  nsfwHint: $("nsfwHint"),
  img2imgControls: $("img2imgControls"),
  outfitInput: $("outfitInput"),
  actionInput: $("actionInput"),
  promptComposeHint: $("promptComposeHint"),
  videoSection: $("videoSection"),
  frames: $("frames"),
  fps: $("fps"),
  motionBucket: $("motionBucket"),
  motionLabel: $("motionLabel"),
  batchSection: $("batchSection"),
  samplerSelect: $("samplerSelect"),
  schedulerSelect: $("schedulerSelect"),
  width: $("width"),
  height: $("height"),
  steps: $("steps"),
  cfgScale: $("cfgScale"),
  clipSkip: $("clipSkip"),
  seed: $("seed"),
  lockSeed: $("lockSeed"),
  batchSize: $("batchSize"),
  batchCount: $("batchCount"),
  seedMode: $("seedMode"),
  promptVariations: $("promptVariations"),
  variationSuffix: $("variationSuffix"),
  prompt: $("prompt"),
  negativePrompt: $("negativePrompt"),
  generateBtn: $("generateBtn"),
  batchBtn: $("batchBtn"),
  cancelBtn: $("cancelBtn"),
  gallery: $("gallery"),
  queueBar: $("queueBar"),
  queueStats: $("queueStats"),
  progressFill: $("progressFill"),
  genStatus: $("genStatus"),
  genStatusMessage: $("genStatusMessage"),
  genStatusPercent: $("genStatusPercent"),
  genProgressFill: $("genProgressFill"),
  genLog: $("genLog"),
  settingsBtn: $("settingsBtn"),
  settingsDialog: $("settingsDialog"),
  backendType: $("backendType"),
  comfyuiUrl: $("comfyuiUrl"),
  automatic1111Url: $("automatic1111Url"),
  saveToDisk: $("saveToDisk"),
  saveSettingsBtn: $("saveSettingsBtn"),
  lightbox: $("lightbox"),
  lightboxImg: $("lightboxImg"),
  lightboxVideo: $("lightboxVideo"),
  lightboxMeta: $("lightboxMeta"),
  lightboxClose: $("lightboxClose"),
  randomSeedBtn: $("randomSeedBtn"),
  applyBar: $("applyBar"),
  applySummary: $("applySummary"),
  applySettingsBtn: $("applySettingsBtn"),
};

function setStatus(connected, label) {
  els.backendStatus.classList.toggle("connected", connected);
  els.backendStatus.classList.toggle("disconnected", !connected);
  els.backendStatus.querySelector(".label").textContent = label;
}

function fillSelect(select, items, fallback = ["euler"]) {
  const current = select.value;
  const list = [...(items?.length ? items : fallback)];
  if (current && !list.includes(current)) list.unshift(current);
  select.innerHTML = "";
  for (const item of list) {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    select.appendChild(opt);
  }
  if (current && [...select.options].some((o) => o.value === current)) {
    select.value = current;
  }
}

function setSelectValue(select, value) {
  if (!select) return;
  const str = value == null ? "" : String(value);
  if (str && ![...select.options].some((o) => o.value === str)) {
    const opt = document.createElement("option");
    opt.value = str;
    opt.textContent = str;
    select.appendChild(opt);
  }
  select.value = str;
}

function readSidebarSettings() {
  return {
    model: els.modelSelect?.value || "",
    video_model: els.videoModelSelect?.value || "",
    sampler: els.samplerSelect?.value || "euler",
    scheduler: els.schedulerSelect?.value || "normal",
    width: Number(els.width.value) || 1024,
    height: Number(els.height.value) || 1024,
    steps: Number(els.steps.value) || 28,
    cfg_scale: Number(els.cfgScale.value) || 7,
    clip_skip: Number(els.clipSkip.value) || 1,
    seed: Number(els.seed.value),
    lock_seed: !!els.lockSeed.checked,
    batch_size: Number(els.batchSize.value) || 1,
    batch_count: Number(els.batchCount.value) || 1,
    seed_mode: els.seedMode.value || "increment",
    frames: Number(els.frames.value) || 25,
    fps: Number(els.fps.value) || 8,
    motion_bucket_id: Number(els.motionBucket.value) || 127,
    similarity: Number(els.similarity.value) || 45,
    keep_face: !!els.keepFace?.checked,
    nsfw: !!els.nsfwToggle?.checked,
  };
}

function writeSidebarSettings(settings) {
  if (!settings) return;
  if ("model" in settings) setSelectValue(els.modelSelect, settings.model || "");
  if ("video_model" in settings) {
    const requested = settings.video_model || "";
    const allowed = [...(els.videoModelSelect?.options || [])].map((opt) => opt.value);
    setSelectValue(els.videoModelSelect, !requested || allowed.includes(requested) ? requested : "");
  }
  if (settings.sampler) setSelectValue(els.samplerSelect, settings.sampler);
  if (settings.scheduler) setSelectValue(els.schedulerSelect, settings.scheduler);
  if (settings.width) els.width.value = settings.width;
  if (settings.height) els.height.value = settings.height;
  if (settings.steps) els.steps.value = settings.steps;
  if (settings.cfg_scale != null) els.cfgScale.value = settings.cfg_scale;
  if (settings.clip_skip) els.clipSkip.value = settings.clip_skip;
  if (settings.seed != null) els.seed.value = settings.seed;
  if ("lock_seed" in settings) {
    els.lockSeed.checked = !!settings.lock_seed;
    state.lockedSeed = settings.lock_seed && Number(settings.seed) >= 0 ? Number(settings.seed) : null;
  }
  if (settings.batch_size) els.batchSize.value = settings.batch_size;
  if (settings.batch_count) els.batchCount.value = settings.batch_count;
  if (settings.seed_mode) els.seedMode.value = settings.seed_mode;
  if (settings.frames) els.frames.value = settings.frames;
  if (settings.fps) els.fps.value = settings.fps;
  if (settings.motion_bucket_id) {
    els.motionBucket.value = settings.motion_bucket_id;
    updateMotionLabel();
  }
  if (settings.similarity != null) {
    els.similarity.value = settings.similarity;
    updateSimilarityLabel();
  }
  if ("keep_face" in settings && els.keepFace) {
    els.keepFace.checked = !!settings.keep_face;
    updateKeepFaceHint();
  }
  if ("nsfw" in settings && els.nsfwToggle) {
    els.nsfwToggle.checked = !!settings.nsfw;
    updateNsfwHint();
  }
  syncSizeChips();
}

function syncSizeChips() {
  const w = String(els.width.value);
  const h = String(els.height.value);
  document.querySelectorAll("#sizePresets .chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.w === w && chip.dataset.h === h);
  });
}

function settingsEqual(a, b) {
  return !!a && !!b && JSON.stringify(a) === JSON.stringify(b);
}

function isSidebarDirty() {
  return !state.applied || !settingsEqual(readSidebarSettings(), state.applied);
}

function formatAppliedSummary(settings) {
  if (!settings) return "Click Apply to lock sampler, size, and steps";
  const seed = settings.lock_seed && Number(settings.seed) >= 0 ? `seed ${settings.seed}` : "random seed";
  return `${settings.sampler} · ${settings.scheduler} · ${settings.steps} steps · CFG ${settings.cfg_scale} · ${settings.width}×${settings.height} · ${seed}`;
}

function updateApplyDirty() {
  const dirty = isSidebarDirty();
  els.applyBar?.classList.toggle("dirty", dirty);
  if (els.applySummary) {
    els.applySummary.textContent = dirty
      ? "Unapplied changes — click Apply to lock them in"
      : formatAppliedSummary(state.applied);
  }
  if (els.applySettingsBtn) {
    els.applySettingsBtn.textContent = dirty ? "Apply changes" : "Applied";
  }
}

function persistAppliedLocal(settings) {
  try {
    localStorage.setItem(APPLIED_STORAGE_KEY, JSON.stringify(settings));
  } catch {}
}

function loadAppliedLocal() {
  try {
    const raw = localStorage.getItem(APPLIED_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function toApiDefaults(settings) {
  return {
    ...settings,
    model: settings.model || null,
    video_model: settings.video_model || null,
  };
}

function applySidebarSettings({ persist = true, toast = false } = {}) {
  const settings = readSidebarSettings();
  state.applied = settings;
  persistAppliedLocal(settings);
  if (persist) {
    API.post("/api/generation-defaults", toApiDefaults(settings)).catch(() => {});
  }
  updateApplyDirty();
  if (toast) {
    Toast.success(`Applied ${settings.sampler} · ${settings.steps} steps · CFG ${settings.cfg_scale}`);
  }
  return settings;
}

function commitSidebarForGenerate() {
  if (isSidebarDirty()) applySidebarSettings({ persist: true, toast: false });
  return state.applied || readSidebarSettings();
}

async function restoreAppliedSettings() {
  let saved = null;
  try {
    const remote = await API.get("/api/generation-defaults");
    if (remote?.saved) saved = remote;
  } catch {}
  if (!saved) saved = loadAppliedLocal();
  if (saved) {
    writeSidebarSettings(saved);
    if (els.modelSelect.value && state.backend?.models && !state.backend.models.includes(els.modelSelect.value)) {
      els.modelSelect.value = "";
    }
    applyZImageSamplingSettings();
    updateNsfwHint();
    state.applied = readSidebarSettings();
    persistAppliedLocal(state.applied);
  } else {
    applyZImageSamplingSettings();
    updateNsfwHint();
    state.applied = readSidebarSettings();
  }
  updateApplyDirty();
}

function similarityToDenoise(similarity) {
  return Math.max(0.02, 1 - similarity / 100);
}

function keepFaceActive() {
  return state.mode === "img2img" && !!els.keepFace?.checked;
}

function selectedCheckpointName() {
  return els.modelSelect?.value || state.backend?.default_model || "";
}

function selectedCheckpointArch() {
  const model = selectedCheckpointName();
  if (model && state.backend?.model_arch?.[model]) return state.backend.model_arch[model];
  const lowered = model.toLowerCase();
  if (/(z[_-]?image|zimage)/.test(lowered)) return "zimage";
  if (/(sd15|sd[_-]?1[._-]?5|v1-5|realisticvision|realistic[_-]?vision)/.test(lowered) && !/xl/.test(lowered)) {
    return "sd15";
  }
  return "sdxl";
}

function isZImageSelected() {
  return selectedCheckpointArch() === "zimage";
}

function currentSamplingSnapshot() {
  return {
    steps: Number(els.steps.value) || 28,
    cfg_scale: Number(els.cfgScale.value) || 7,
    sampler: els.samplerSelect?.value || "euler",
    scheduler: els.schedulerSelect?.value || "normal",
  };
}

function looksLikeZImageSampling(snapshot) {
  const steps = Number(snapshot.steps);
  return steps >= 8 && steps <= 9 && Number(snapshot.cfg_scale) === 1;
}

function applyZImageSamplingSettings() {
  if (isZImageSelected()) {
    if (!state.zImageSamplingActive) {
      const current = currentSamplingSnapshot();
      if (!looksLikeZImageSampling(current)) state.checkpointSampling = current;
      state.zImageSamplingActive = true;
    }
    const steps = Number(els.steps.value) || 8;
    if (steps < 8 || steps > 9) els.steps.value = 8;
    els.cfgScale.value = 1;
    setSelectValue(els.samplerSelect, "res_multistep");
    setSelectValue(els.schedulerSelect, "simple");
    return;
  }
  if (state.zImageSamplingActive) {
    const saved = state.checkpointSampling || { steps: 28, cfg_scale: 7, sampler: "euler", scheduler: "normal" };
    els.steps.value = saved.steps;
    els.cfgScale.value = saved.cfg_scale;
    setSelectValue(els.samplerSelect, saved.sampler);
    setSelectValue(els.schedulerSelect, saved.scheduler);
    state.zImageSamplingActive = false;
  }
}

function facePreserveStatus() {
  const arch = selectedCheckpointArch();
  const byArch = state.backend?.face_preserve_by_arch?.[arch];
  if (byArch) return byArch;
  return {
    available: !!state.backend?.face_preserve_available,
    detail: state.backend?.face_preserve_detail || "",
  };
}

function updateKeepFaceHint() {
  if (!els.keepFaceHint) return;
  if (state.mode !== "img2img") {
    els.keepFaceHint.textContent = "";
    return;
  }
  const status = facePreserveStatus();
  const arch = selectedCheckpointArch();
  const archLabel = arch === "zimage" ? "Z-Image Turbo" : arch === "sd15" ? "SD 1.5" : "SDXL";
  const model = selectedCheckpointName();
  if (!els.keepFace?.checked) {
    els.keepFaceHint.textContent = "Off: img2img uses Similarity only, same as before.";
    return;
  }
  if (!state.backend) {
    els.keepFaceHint.textContent =
      "Keep face needs ComfyUI. If FaceID files for this checkpoint are missing, generation still runs with plain img2img.";
    return;
  }
  if (status.available) {
    if (arch === "zimage") {
      els.keepFaceHint.textContent =
        `On: the source face is copied onto the Z-Image result${model ? ` (${model})` : ""}. Similarity still controls how much of the original scene stays.`;
    } else {
      els.keepFaceHint.textContent =
        `On: FaceID holds the person (${archLabel}${model ? `, ${model}` : ""}). Similarity still controls how much of the original scene stays, with enough change for pose, clothes, and weather.`;
    }
    return;
  }
  els.keepFaceHint.textContent = status.detail
    || `Keep face is unavailable for this ${archLabel} checkpoint. Generation still runs with plain img2img.`;
}

function updateNsfwHint() {
  if (!els.nsfwHint) return;
  const isVideo = state.mode === "txt2video" || state.mode === "img2video";
  if (els.nsfwField) els.nsfwField.hidden = isVideo;
  els.nsfwHint.hidden = isVideo;
  if (isVideo) {
    els.nsfwHint.textContent = "";
    return;
  }
  const zImage = isZImageSelected();
  if (els.nsfwToggle) els.nsfwToggle.disabled = !zImage;
  if (!zImage) {
    els.nsfwHint.textContent = "NSFW LoRA applies only to Z-Image. This model generates without it.";
    return;
  }
  if (!els.nsfwToggle?.checked) {
    els.nsfwHint.textContent = "Off: the Z-Image NSFW LoRA is not applied.";
    return;
  }
  if (state.backend && !state.backend.nsfw_lora_available) {
    els.nsfwHint.textContent = state.backend.nsfw_lora_detail
      || "NSFW is on, but NSFW_master_ZIT_000017532.safetensors was not found in the LoRA folder. Generation continues without that LoRA.";
    return;
  }
  els.nsfwHint.textContent =
    "On: NSFW_master_ZIT_000017532.safetensors loads at strength 0.8 for Z-Image txt2img and img2img.";
}

function composeImg2imgPrompt(prompt, outfit, scene, action) {
  const clean = (value) => String(value || "").trim().replace(/\s+/g, " ");
  const base = clean(prompt);
  const extras = [];
  const actionText = clean(action);
  const outfitText = clean(outfit);
  const sceneText = clean(scene);
  const present = (needle) => needle && base.toLowerCase().includes(needle.toLowerCase());
  if (actionText && !present(actionText)) extras.push(actionText);
  if (outfitText && !present(outfitText)) {
    const wearing = /^wearing\s/i.test(outfitText) ? outfitText : `wearing ${outfitText}`;
    if (!present(wearing) && !present(outfitText)) extras.push(wearing);
  }
  if (sceneText && !present(sceneText)) extras.push(sceneText);
  return [...extras, base].filter(Boolean).join(", ");
}

function updateSimilarityLabel() {
  const value = Number(els.similarity.value);
  let text = "moderate change";
  if (keepFaceActive() && facePreserveStatus().available) {
    if (value >= 75) text = "keep more of the original scene, face locked";
    else if (value >= 50) text = "change the scene, keep the face";
    else if (value >= 25) text = "rewrite pose and scene, keep the face";
    else text = "heavy rework, keep the face";
  } else if (value >= 75) text = "keep most of the original";
  else if (value >= 50) text = "balanced change";
  else if (value >= 25) text = "significant change";
  else text = "heavy rework";
  els.similarityLabel.textContent = `${value}% — ${text}`;
}

function updateMotionLabel() {
  const value = Number(els.motionBucket.value);
  let text = "balanced motion";
  if (value < 64) text = "subtle motion";
  else if (value > 180) text = "high motion";
  els.motionLabel.textContent = `${value} — ${text}`;
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.mode === mode);
  });

  const needsImage = mode === "img2img" || mode === "img2video";
  const needsSimilarity = needsImage;
  const isVideo = mode === "txt2video" || mode === "img2video";

  els.sourceImageSection.hidden = !needsImage;
  els.similaritySection.hidden = !needsSimilarity;
  if (els.keepFaceField) els.keepFaceField.hidden = mode !== "img2img";
  if (els.keepFaceHint) els.keepFaceHint.hidden = mode !== "img2img";
  if (els.img2imgControls) els.img2imgControls.hidden = mode !== "img2img";
  if (els.promptComposeHint) els.promptComposeHint.hidden = mode !== "img2img";
  updateKeepFaceHint();
  updateNsfwHint();
  updateSimilarityLabel();
  els.videoSection.hidden = !isVideo;
  els.videoModelField.classList.toggle("hidden", !isVideo);
  els.checkpointField.classList.toggle("hidden", isVideo && mode === "img2video");
  els.batchSection.hidden = isVideo;
  els.batchBtn.hidden = isVideo;

  els.generateBtn.querySelector(".btn-label").textContent = MODE_LABELS[mode] || "Generate";

  if (isVideo) {
    if (Number(els.width.value) === 1024 && Number(els.height.value) === 1024) {
      els.width.value = 1024;
      els.height.value = 576;
    }
    els.cfgScale.value = Math.min(Number(els.cfgScale.value), 4);
  }

  applyCapabilityHints();
  updateApplyDirty();
}

function applyCapabilityHints() {
  const caps = state.backend?.capabilities || ["txt2img", "img2img"];
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    const supported = caps.includes(tab.dataset.mode);
    tab.classList.toggle("disabled", !supported);
    tab.title = supported ? "" : "Requires ComfyUI with Wan 2.2 or SVD for video modes";
  });
}

function getPayload() {
  const profile = ProfileManager.getActive();
  let prompt = els.prompt.value.trim();
  const scene = document.getElementById("sceneInput")?.value?.trim() || "";
  const outfit = state.mode === "img2img" ? (els.outfitInput?.value?.trim() || "") : "";
  const action = state.mode === "img2img" ? (els.actionInput?.value?.trim() || "") : "";
  const gen = commitSidebarForGenerate();

  // If character is active and prompt doesn't already include appearance, merge
  if (profile && scene && !prompt.includes(profile.hair || "___")) {
    const appearance = profile.prompt_prefix || [
      profile.age_range,
      profile.ethnicity,
      profile.hair && `${profile.hair} hair`,
      profile.eyes && `${profile.eyes} eyes`,
      profile.art_style,
    ].filter(Boolean).join(", ");
    if (appearance && !prompt.startsWith(appearance.slice(0, 20))) {
      prompt = [appearance, scene, prompt].filter(Boolean).join(", ");
    }
  }

  return {
    prompt,
    outfit,
    scene: state.mode === "img2img" ? scene : "",
    action,
    negative_prompt: els.negativePrompt.value.trim(),
    profile_id: ProfileManager.activeId || null,
    profile_name: ProfileManager.getActive()?.name || null,
    mode: state.mode,
    width: Number(gen.width),
    height: Number(gen.height),
    steps: Number(gen.steps),
    cfg_scale: Number(gen.cfg_scale),
    sampler: gen.sampler || "euler",
    scheduler: gen.scheduler || "normal",
    seed: Number(gen.seed),
    batch_size: Number(gen.batch_size),
    model: gen.model || null,
    clip_skip: Number(gen.clip_skip) || 1,
    denoise: similarityToDenoise(Number(gen.similarity)),
    init_image: state.sourceImageB64,
    keep_face: state.mode === "img2img" ? !!els.keepFace?.checked : false,
    nsfw: !!gen.nsfw,
    frames: Number(gen.frames),
    fps: Number(gen.fps),
    video_model: gen.video_model || null,
    motion_bucket_id: Number(gen.motion_bucket_id),
  };
}

function validateRequest() {
  const payload = getPayload();
  const composed = state.mode === "img2img"
    ? composeImg2imgPrompt(payload.prompt, payload.outfit, payload.scene, payload.action)
    : payload.prompt;
  if (!composed && state.mode !== "img2video") {
    Toast.warn(state.mode === "img2img"
      ? "Enter a prompt, or fill outfit, scene, or action."
      : "Enter a prompt first.");
    return false;
  }
  if ((state.mode === "img2img" || state.mode === "img2video") && !payload.init_image) {
    Toast.warn("Add a source image for this mode.");
    return false;
  }
  if ((state.mode === "txt2video" || state.mode === "img2video") && state.backend) {
    if (!state.backend.capabilities?.includes(state.mode)) {
      Toast.error("Video modes need ComfyUI with Wan 2.2 or an SVD model.");
      return false;
    }
  }
  return true;
}

function imageSrc(b64, mime = "image/png") {
  return `data:${mime};base64,${b64}`;
}

function videoSrc(b64) {
  return imageSrc(b64, "video/mp4");
}

function addMediaCard({ images = [], videos = [], seeds, prompt, label, status = "completed", error, mode, filename, filenames }) {
  if (status !== "completed") {
    const card = document.createElement("article");
    card.className = `card placeholder status-${status || "running"}`;
    card.dataset.jobCard = "1";
    const title = label || (status === "queued" ? "Queued" : "Generating…");
    const sub = error || prompt || "Working…";
    card.innerHTML = `<div class="placeholder-title">${title}</div><div class="placeholder-sub">${sub}</div>`;
    els.gallery.prepend(card);
    return card;
  }

  videos.forEach((vid, index) => {
    const seed = seeds?.[index];
    const file = filenames?.[index] || filename;
    const card = document.createElement("article");
    card.className = "card";
    if (file) card.dataset.filename = file;
    card.innerHTML = `
      <video src="${typeof vid === "string" && !vid.startsWith("http") && vid.length < 400 ? `/api/output/${encodeURIComponent(vid)}` : videoSrc(vid)}" muted loop playsinline></video>
      <div class="card-body">
        <div><strong>Video</strong> · Seed ${seed ?? "?"}</div>
        <div class="truncate">${prompt || file || ""}</div>
      </div>
      <div class="card-actions">
        <button class="btn ghost" type="button" data-action="download">Download</button>
        <button class="btn ghost" type="button" data-action="reuse">Reuse seed</button>
        ${file ? '<button class="btn ghost danger" type="button" data-action="delete">Delete</button>' : ""}
      </div>
    `;
    const video = card.querySelector("video");
    const srcIsFile = file && (!vid || String(vid).endsWith(".mp4") || String(vid) === file);
    if (srcIsFile) {
      video.src = `/api/output/${encodeURIComponent(file)}`;
    }
    video.addEventListener("click", () => {
      if (srcIsFile) window.open(`/api/output/${encodeURIComponent(file)}`, "_blank");
      else openLightbox(null, vid, seed, prompt, true);
    });
    video.addEventListener("mouseenter", () => video.play().catch(() => {}));
    video.addEventListener("mouseleave", () => { video.pause(); video.currentTime = 0; });
    card.querySelector('[data-action="download"]').addEventListener("click", () => {
      if (file) window.open(`/api/output/${encodeURIComponent(file)}`, "_blank");
      else downloadVideo(vid, seed);
    });
    card.querySelector('[data-action="reuse"]').addEventListener("click", () => reuseSeed(seed));
    card.querySelector('[data-action="delete"]')?.addEventListener("click", () => deleteOutputFile(file, card));
    els.gallery.prepend(card);
  });

  images.forEach((img, index) => {
    const seed = seeds?.[index];
    const file = filenames?.[index] || filename;
    const isFileRef = file && (!img || String(img).endsWith(".png") || String(img).endsWith(".jpg") || String(img) === file);
    const card = document.createElement("article");
    card.className = "card";
    if (file) card.dataset.filename = file;
    const imgSrc = isFileRef
      ? `/api/output/${encodeURIComponent(file)}`
      : imageSrc(img);
    card.innerHTML = `
      <img src="${imgSrc}" alt="Generated image" />
      <div class="card-body">
        <div><strong>${mode === "img2img" ? "Img2Img" : "Image"}</strong> · Seed ${seed ?? "?"}</div>
        <div class="truncate">${prompt || file || ""}</div>
      </div>
      <div class="card-actions">
        <button class="btn ghost" type="button" data-action="download">Download</button>
        <button class="btn ghost" type="button" data-action="reuse">Reuse seed</button>
        <button class="btn ghost" type="button" data-action="animate">→ Video</button>
        <button class="btn ghost" type="button" data-action="set-ref" title="Save as character reference">Ref</button>
        <button class="btn ghost" type="button" data-action="set-thumb" title="Set character thumbnail">Thumb</button>
        ${file ? '<button class="btn ghost danger" type="button" data-action="delete">Delete</button>' : ""}
      </div>
    `;
    card.querySelector("img").addEventListener("click", () => {
      if (isFileRef) window.open(imgSrc, "_blank");
      else openLightbox(img, null, seed, prompt, false);
    });
    card.querySelector('[data-action="download"]').addEventListener("click", () => {
      if (file) {
        const a = document.createElement("a");
        a.href = `/api/output/${encodeURIComponent(file)}`;
        a.download = file;
        a.click();
      } else downloadImage(img, seed);
    });
    card.querySelector('[data-action="reuse"]').addEventListener("click", () => reuseSeed(seed));
    card.querySelector('[data-action="animate"]').addEventListener("click", async () => {
      if (isFileRef) {
        // fetch as blob -> b64 for img2video source
        try {
          const res = await fetch(`/api/output/${encodeURIComponent(file)}`);
          const blob = await res.blob();
          const b64 = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result).split(",")[1]);
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });
          useAsVideoSource(b64);
        } catch (err) {
          Toast.error(err.message || "Could not load image");
        }
      } else useAsVideoSource(img);
    });
    card.querySelector('[data-action="set-ref"]')?.addEventListener("click", async () => {
      if (isFileRef) {
        try {
          const res = await fetch(`/api/output/${encodeURIComponent(file)}`);
          const blob = await res.blob();
          const b64 = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result).split(",")[1]);
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });
          ProfileManager.setReferenceFromImage(b64);
        } catch (err) {
          Toast.error(err.message || "Could not load image");
        }
      } else ProfileManager.setReferenceFromImage(img);
    });
    card.querySelector('[data-action="set-thumb"]')?.addEventListener("click", async () => {
      if (isFileRef) {
        try {
          const res = await fetch(`/api/output/${encodeURIComponent(file)}`);
          const blob = await res.blob();
          const b64 = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result).split(",")[1]);
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });
          ProfileManager.setThumbnailFromImage(b64);
        } catch (err) {
          Toast.error(err.message || "Could not load image");
        }
      } else ProfileManager.setThumbnailFromImage(img);
    });
    card.querySelector('[data-action="delete"]')?.addEventListener("click", () => deleteOutputFile(file, card));
    els.gallery.prepend(card);
  });
}

async function deleteOutputFile(filename, cardEl) {
  if (!filename) return;
  try {
    const result = await API.del(`/api/output/${encodeURIComponent(filename)}`);
    cardEl?.remove();
    const n = result.files_removed ?? 1;
    Toast.success(n ? `Deleted ${filename}` : "Deleted");
    HistoryPanel.load();
  } catch (err) {
    Toast.error(err.message || "Delete failed");
  }
}

async function loadGalleryFromDisk() {
  try {
    const files = await API.get("/api/output");
    if (!Array.isArray(files) || !files.length) return;
    // Render oldest→newest so prepend leaves newest on top
    for (const f of [...files].reverse().slice(-24)) {
      const isVideo = f.media_type === "video";
      addMediaCard({
        images: isVideo ? [] : [f.filename],
        videos: isVideo ? [f.filename] : [],
        filenames: [f.filename],
        filename: f.filename,
        prompt: f.filename,
        mode: isVideo ? "img2video" : "txt2img",
      });
    }
  } catch {}
}

function reuseSeed(seed) {
  els.seed.value = seed;
  els.lockSeed.checked = true;
  state.lockedSeed = seed;
}

function useAsVideoSource(imgB64) {
  setSourceImage(imgB64);
  const tab = document.querySelector('.mode-tab[data-mode="img2video"]');
  if (tab) tab.click();
}

function openLightbox(img, vid, seed, prompt, isVideo) {
  els.lightboxImg.hidden = isVideo;
  els.lightboxVideo.hidden = !isVideo;
  if (isVideo) {
    els.lightboxVideo.src = videoSrc(vid);
    els.lightboxVideo.load();
  } else {
    els.lightboxImg.src = imageSrc(img);
  }
  els.lightboxMeta.textContent = `Seed ${seed ?? "?"} — ${prompt || ""}`;
  els.lightbox.showModal();
}

function downloadImage(b64, seed) {
  const a = document.createElement("a");
  a.href = imageSrc(b64);
  a.download = `local_studio_${seed ?? Date.now()}.png`;
  a.click();
}

function downloadVideo(b64, seed) {
  const a = document.createElement("a");
  a.href = videoSrc(b64);
  a.download = `local_studio_${seed ?? Date.now()}.mp4`;
  a.click();
}

function setBusy(busy) {
  els.generateBtn.disabled = busy;
  els.batchBtn.disabled = busy;
  const label = MODE_LABELS[state.mode] || "Generate";
  els.generateBtn.querySelector(".btn-label").textContent = busy ? "Working…" : label;
}

async function refreshBackend() {
  try {
    const info = await API.get("/api/backend");
    if (!info.connected) {
      setStatus(false, info.error || "No backend");
      state.backend = null;
      return;
    }
    setStatus(true, info.name || "Connected");
    const draft = readSidebarSettings();
    fillSelect(els.modelSelect, ["", ...info.models]);
    els.modelSelect.querySelector("option").textContent = "(auto / default)";
    fillSelect(els.videoModelSelect, ["", ...(info.video_models || [])]);
    if (els.videoModelSelect.querySelector("option")) {
      els.videoModelSelect.querySelector("option").textContent = "(auto)";
    }
    if (els.videoModelSelect.value && !(info.video_models || []).includes(els.videoModelSelect.value)) {
      els.videoModelSelect.value = "";
    }
    fillSelect(els.samplerSelect, info.samplers, ["euler", "dpmpp_2m", "ddim"]);
    fillSelect(els.schedulerSelect, info.schedulers, ["normal", "karras"]);
    writeSidebarSettings(draft);
    if (els.modelSelect.value && !(info.models || []).includes(els.modelSelect.value)) {
      els.modelSelect.value = "";
    }
    state.backend = info;
    applyZImageSamplingSettings();
    applyCapabilityHints();
    updateKeepFaceHint();
    updateNsfwHint();
    updateSimilarityLabel();
  } catch {
    setStatus(false, "Studio offline");
  }
}

els.modelSelect?.addEventListener("change", () => {
  applyZImageSamplingSettings();
  updateKeepFaceHint();
  updateNsfwHint();
  updateSimilarityLabel();
  updateApplyDirty();
});

function isAcceptedSourceFile(file) {
  if (!file) return false;
  const type = (file.type || "").toLowerCase();
  if (type.startsWith("image/")) return true;
  // Windows often reports an empty MIME type for .heic / .heif drops.
  const name = (file.name || "").toLowerCase();
  return name.endsWith(".heic") || name.endsWith(".heif") || name.endsWith(".hif");
}

function sourceLooksLikeHeic(file, b64) {
  const type = (file?.type || "").toLowerCase();
  const name = (file?.name || "").toLowerCase();
  if (type === "image/heic" || type === "image/heif" || name.endsWith(".heic") || name.endsWith(".heif") || name.endsWith(".hif")) {
    return true;
  }
  try {
    const head = atob((b64 || "").slice(0, 48));
    return head.slice(4, 8) === "ftyp";
  } catch {
    return false;
  }
}

async function prepareSourceImage(file, b64) {
  if (!sourceLooksLikeHeic(file, b64)) return b64;
  const result = await API.post("/api/prepare-source-image", { image: b64 });
  return result.image;
}

async function loadSourceFile(file) {
  const b64 = await readFileAsB64(file);
  return prepareSourceImage(file, b64);
}

function readFileAsB64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result;
      resolve(result.split(",")[1]);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function setSourceImage(b64) {
  state.sourceImageB64 = b64;
  els.sourcePreview.src = imageSrc(b64);
  els.sourcePreview.hidden = false;
  els.dropzoneEmpty.hidden = true;
  els.clearSourceBtn.hidden = false;
}

function clearSourceImage() {
  state.sourceImageB64 = null;
  els.sourcePreview.hidden = true;
  els.sourcePreview.src = "";
  els.dropzoneEmpty.hidden = false;
  els.clearSourceBtn.hidden = true;
  els.sourceImageInput.value = "";
}

function populateAssistantModels(status, configuredModel) {
  const select = $("assistantModel");
  if (!select) return;
  const models = status?.models || [];
  const current = configuredModel || select.value || "qwen2.5:3b";
  if (!models.length) {
    select.innerHTML = `<option value="${current}">${current}</option>`;
    select.value = current;
    return;
  }
  select.innerHTML = "";
  for (const name of models) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    select.appendChild(opt);
  }
  const pick = status?.effective_model || current;
  select.value = [...select.options].some((o) => o.value === pick) ? pick : current;
}

async function loadSettings() {
  const settings = await API.get("/api/settings");
  els.backendType.value = settings.backend_type;
  els.comfyuiUrl.value = settings.comfyui_url;
  els.automatic1111Url.value = settings.automatic1111_url;
  els.saveToDisk.checked = settings.save_to_disk;
  if ($("assistantEnabled")) $("assistantEnabled").checked = settings.assistant_enabled !== false;
  if ($("assistantProvider")) $("assistantProvider").value = settings.assistant_provider || "ollama";
  if ($("assistantUrl")) $("assistantUrl").value = settings.assistant_url || "http://127.0.0.1:11434";
  if ($("assistantApiKey")) $("assistantApiKey").value = settings.assistant_api_key || "";
  if ($("assistantTemperature")) $("assistantTemperature").value = settings.assistant_temperature ?? 0.8;
  const status = await PromptAssistant.checkStatus();
  populateAssistantModels(status, settings.assistant_model || "qwen2.5:3b");
}

async function saveSettings(e) {
  e.preventDefault();
  await API.post("/api/settings", {
    backend_type: els.backendType.value,
    comfyui_url: els.comfyuiUrl.value,
    automatic1111_url: els.automatic1111Url.value,
    save_to_disk: els.saveToDisk.checked,
    assistant_enabled: $("assistantEnabled")?.checked ?? true,
    assistant_provider: $("assistantProvider")?.value || "ollama",
    assistant_url: $("assistantUrl")?.value || "http://127.0.0.1:11434",
    assistant_model: $("assistantModel")?.value || "qwen2.5:3b",
    assistant_api_key: $("assistantApiKey")?.value || "",
    assistant_temperature: Number($("assistantTemperature")?.value) || 0.8,
  });
  els.settingsDialog.close();
  await refreshBackend();
  await ComfyUIStatus.refresh();
  await PromptAssistant.checkStatus();
}

function showGenStatus(show) {
  els.genStatus.hidden = !show;
}

function updateGenStatusUI(data) {
  const percent = Math.round(data.percent ?? 0);
  els.genStatusMessage.textContent = data.message || "Working…";
  els.genStatusPercent.textContent = `${percent}%`;
  els.genProgressFill.style.width = `${percent}%`;
  if (data.log?.length) {
    els.genLog.textContent = data.log.join("\n");
    els.genLog.scrollTop = els.genLog.scrollHeight;
  }
}

async function pollProgress() {
  try {
    updateGenStatusUI(await API.get("/api/progress"));
  } catch {}
}

function startProgressPolling() {
  showGenStatus(true);
  els.genLog.textContent = "";
  els.genProgressFill.style.width = "0%";
  els.genStatusPercent.textContent = "0%";
  if (state.progressPolling) return;
  state.progressPolling = setInterval(pollProgress, 600);
  pollProgress();
}

function stopProgressPolling(finalMessage) {
  if (state.progressPolling) {
    clearInterval(state.progressPolling);
    state.progressPolling = null;
  }
  pollProgress().finally(() => {
    if (finalMessage) {
      els.genStatusMessage.textContent = finalMessage;
      els.genStatusPercent.textContent = "100%";
      els.genProgressFill.style.width = "100%";
    }
    setTimeout(() => showGenStatus(false), finalMessage ? 2000 : 0);
  });
}

async function generateOnce() {
  if (!validateRequest()) return;
  setBusy(true);
  startProgressPolling();
  try {
    const payload = getPayload();
    const result = await API.post("/api/generate", payload);
    stopProgressPolling("Generation complete");
    const shownPrompt = payload.mode === "img2img"
      ? composeImg2imgPrompt(payload.prompt, payload.outfit, payload.scene, payload.action)
      : payload.prompt;
    addMediaCard({
      images: result.images,
      videos: result.videos,
      seeds: result.seeds,
      prompt: shownPrompt,
      mode: payload.mode,
      filenames: result.metadata?.files || [],
    });
    const faceStatus = result.metadata?.face_preserve;
    const nsfwStatus = result.metadata?.nsfw_lora;
    if (faceStatus === "fallback" || faceStatus === "unavailable") {
      Toast.warn(result.metadata?.face_preserve_detail
        || "Generated with plain img2img. Keep face was unavailable for this checkpoint.");
    } else if (nsfwStatus === "missing" || nsfwStatus === "inactive") {
      Toast.warn(result.metadata?.nsfw_lora_detail
        || "Generated without the Z-Image NSFW LoRA.");
    } else {
      Toast.success(`${result.videos?.length ? "Video" : "Image"} generated`);
    }
    HistoryPanel.load();
    if (!els.lockSeed.checked) {
      els.seed.value = -1;
    } else if (result.seeds?.length) {
      els.seed.value = result.seeds[0];
      state.lockedSeed = result.seeds[0];
    }
    if (state.applied) {
      state.applied.seed = Number(els.seed.value);
      state.applied.lock_seed = els.lockSeed.checked;
      persistAppliedLocal(state.applied);
    }
    updateApplyDirty();
  } catch (err) {
    stopProgressPolling();
    showGenStatus(false);
    Toast.error(err.message || String(err));
  } finally {
    setBusy(false);
  }
}

async function queueBatch() {
  if (!validateRequest()) return;
  setBusy(true);
  try {
    const payload = {
      ...getPayload(),
      batch_count: Number(els.batchCount.value),
      seed_mode: els.seedMode.value,
      prompt_variations: els.promptVariations.value
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean),
      use_variation_suffix: els.variationSuffix.checked,
    };
    await API.post("/api/batch", payload);
    els.queueBar.hidden = false;
    els.cancelBtn.hidden = false;
    startQueuePolling();
    Toast.info(`Queued ${payload.batch_count} batch job(s)`);
  } catch (err) {
    Toast.error(err.message || String(err));
  } finally {
    setBusy(false);
  }
}

function updateQueueUI(data) {
  const { status, jobs } = data;
  const done = status.completed + status.failed;
  const total = status.total || 1;
  els.queueStats.textContent = `Queue: ${status.running ? "running" : "idle"} — ${done}/${total} done — ${status.queued} waiting`;
  els.progressFill.style.width = `${Math.round((done / total) * 100)}%`;

  document.querySelectorAll("[data-job-card]").forEach((el) => el.remove());

  for (const job of jobs.filter((j) => j.status === "running" || j.status === "queued").slice(0, 3)) {
    addMediaCard({ label: job.label, status: job.status, error: job.error, prompt: job.prompt });
  }

  for (const job of jobs.filter((j) => j.status === "completed" && j.images?.length)) {
    const key = `done-${job.id}`;
    if (document.querySelector(`[data-done="${key}"]`)) continue;
    addMediaCard({
      images: job.images,
      seeds: job.seeds,
      prompt: job.prompt,
      mode: job.mode,
    });
  }

  if (status.queued === 0 && status.running === 0 && status.total > 0) {
    els.cancelBtn.hidden = true;
  }
}

async function pollQueue() {
  try {
    updateQueueUI(await API.get("/api/queue"));
  } catch {}
}

function startQueuePolling() {
  if (state.polling) return;
  state.polling = setInterval(pollQueue, 1200);
  pollQueue();
}

async function cancelQueue() {
  await API.post("/api/queue/cancel", {});
  await API.post("/api/queue/clear", {});
  els.cancelBtn.hidden = true;
}

function bindPresets() {
  document.querySelectorAll("#sizePresets .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#sizePresets .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      els.width.value = chip.dataset.w;
      els.height.value = chip.dataset.h;
      updateApplyDirty();
    });
  });
}

function bindSourceImage() {
  els.dropzone.addEventListener("click", () => els.sourceImageInput.click());
  els.clearSourceBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearSourceImage();
  });
  els.sourceImageInput.addEventListener("change", async () => {
    const file = els.sourceImageInput.files?.[0];
    if (file) {
      try {
        setSourceImage(await loadSourceFile(file));
      } catch (err) {
        Toast.error(err.message || "Could not read source image");
      }
    }
  });
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (isAcceptedSourceFile(file)) {
      try {
        setSourceImage(await loadSourceFile(file));
      } catch (err) {
        Toast.error(err.message || "Could not read source image");
      }
    }
  });
}

function bindEvents() {
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (tab.classList.contains("disabled")) {
        Toast.warn("This mode needs ComfyUI with Wan 2.2 or an SVD video model.");
        return;
      }
      setMode(tab.dataset.mode);
    });
  });

  els.similarity.addEventListener("input", () => {
    updateSimilarityLabel();
    updateApplyDirty();
  });
  els.keepFace?.addEventListener("change", () => {
    updateKeepFaceHint();
    updateSimilarityLabel();
    updateApplyDirty();
  });
  els.nsfwToggle?.addEventListener("change", () => {
    updateNsfwHint();
    updateApplyDirty();
  });
  els.motionBucket.addEventListener("input", () => {
    updateMotionLabel();
    updateApplyDirty();
  });
  els.generateBtn.addEventListener("click", generateOnce);
  els.batchBtn.addEventListener("click", queueBatch);
  els.cancelBtn.addEventListener("click", cancelQueue);
  els.settingsBtn.addEventListener("click", () => els.settingsDialog.showModal());
  els.saveSettingsBtn.addEventListener("click", saveSettings);
  els.applySettingsBtn?.addEventListener("click", () => {
    applySidebarSettings({ persist: true, toast: true });
  });
  document.querySelector(".settings-scroll")?.addEventListener("input", updateApplyDirty);
  document.querySelector(".settings-scroll")?.addEventListener("change", updateApplyDirty);
  els.randomSeedBtn.addEventListener("click", () => {
    els.seed.value = Math.floor(Math.random() * 2 ** 32);
    updateApplyDirty();
  });
  els.lightboxClose.addEventListener("click", () => els.lightbox.close());
  els.lightbox.addEventListener("click", (e) => {
    if (e.target === els.lightbox) els.lightbox.close();
  });

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!els.generateBtn.disabled) generateOnce();
    }
  });
}

async function init() {
  Toast.init();
  bindPresets();
  bindSourceImage();
  bindEvents();
  ProfileManager.bindEvents();
  HistoryPanel.bindEvents();
  PromptAssistant.bindEvents();
  QualityPresets.bindEvents();
  updateSimilarityLabel();
  updateMotionLabel();
  setMode("txt2img");
  await loadSettings();
  ComfyUIStatus.init();
  await AccessLinks.init();
  await refreshBackend();
  await restoreAppliedSettings();
  await ProfileManager.load();
  await QualityPresets.load();
  await VideoPresets.load();
  await SocialPresets.load();
  await PromptAssistant.checkStatus();
  await HistoryPanel.load();
  await loadGalleryFromDisk();
  setInterval(refreshBackend, 15000);
  setInterval(() => PromptAssistant.checkStatus(), 30000);
}

init();
