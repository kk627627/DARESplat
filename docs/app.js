"use strict";
const $ = (id) => document.getElementById(id);
const { scenes, overall, datasets } = window.BENCHMARK;
const clips = ["bicycle", "bonsai", "garden", "truck", "stump"];
const byId = Object.fromEntries(scenes.map((s) => [s.id, s]));
const words = {
  overview: ["Overview", "项目概览"],
  compare: ["Comparison", "渲染对比"],
  method: ["Method", "方法"],
  results: ["Results", "实验结果"],
  kicker: ["3D Gaussian Splatting", "三维高斯泼溅"],
  title: [
    "Dependency-Aware Redundancy Elimination for Efficient 3D Gaussian Splatting Training",
    "面向高效三维高斯泼溅训练的依赖感知冗余消除",
  ],
  watch: ["Play demo", "播放演示"],
  cta: ["Compare renders", "对比渲染效果"],
  menu: ["Menu", "菜单"],
  close: ["Close", "关闭"],
  seek: ["Video timeline", "视频进度"],
  scenes: ["Novel-view videos", "新视角视频"],
  expand: ["Open video player", "进入放映模式"],
  play: ["Play", "播放"],
  pause: ["Pause", "暂停"],
  less: ["Less training time vs. FastGS", "相对 FastGS 平均节时"],
  all: ["Scenes trained faster", "训练提速场景数"],
  psnr: ["Mean PSNR change", "平均 PSNR 变化"],
  passes: ["Backward passes retained", "保留的逐视角反向传播次数"],
  compareTitle: ["Same view, less training time.", "相同视角，训练更快。"],
  choose: ["Select a scene", "选择场景"],
  wipe: ["Reveal FastGS on the left and DARESplat on the right", "左右拖动，左侧为 FastGS，右侧为 DARESplat"],
  drag: ["Drag to compare the same held-out view.", "拖动分隔线，对比同一测试视角。"],
  view: ["Test view", "测试视角"],
  loading: ["Loading renders…", "正在加载渲染图…"],
  failed: ["Images unavailable. Reselect the scene to retry.", "未能加载图像，请重新选择场景。"],
  methodTitle: ["Where do the savings come from?", "训练时间省在哪里？"],
  methodLead: [
    "DARESplat keeps the FastGS update schedule and every per-view backward pass. It removes repeated work in two stages. Refinement accounts for 77.81% of the total time saved across all 13 scenes.",
    "DARESplat 保持 FastGS 的参数更新节奏，保留每个视角的反向传播，在两个阶段减少重复计算。13 个场景节省的总时间中，77.81% 来自细化阶段。",
  ],
  ivp: ["Index-Free Visibility Processing", "免索引可见性处理"],
  ivpText: [
    "During densification, a single CUDA kernel checks each projected radius and updates statistics for visible Gaussians in place. This removes the visible-index list. During refinement, the statistics kernel is no longer needed.",
    "在致密化阶段，一个 CUDA 内核根据投影半径检测可见性，原位更新可见高斯的统计量，省去构建可见索引列表的步骤。进入细化阶段后，直接跳过统计内核。",
  ],
  wad: ["Windowed Attribute Differentiation", "窗口化属性求导"],
  wadText: [
    "During refinement, scale, rotation and opacity stay fixed for windows of 32 or 64 iterations. DARESplat computes them once, sums the attribute gradients from each view and applies the shared chain rule once before the update. Pruning invalidates the cache.",
    "细化阶段的更新窗口为 32 或 64 次迭代。参数保持不变时，尺度、旋转和不透明度只计算一次。逐视角累积属性梯度，在更新前统一执行一次链式求导。剪枝后缓存失效并重建。",
  ],
  dens: ["Densification", "致密化阶段"],
  refine: ["Refinement", "细化阶段"],
  radius: ["Projected radii in pixels", "投影半径，单位为像素"],
  positive: ["Update only if r > 0", "仅更新 r > 0 的项"],
  window: ["32 or 64 iterations", "32 或 64 次迭代"],
  grad: ["View gradients", "各视角属性梯度"],
  once: ["One shared Jacobian", "一次共享属性回传"],
  resultsTitle: ["Across 13 scenes.", "13 个场景的实测结果。"],
  csv: ["Download CSV", "下载 CSV 数据"],
  filter: ["Filter by dataset", "按数据集筛选"],
  benchmark: ["Per-scene comparison to FastGS", "各场景与 FastGS 的对照结果"],
  protocol: [
    "One NVIDIA GeForce RTX 4090, seed 0, 30,000 iterations, SkipGS disabled. Times cover the synchronized training loop, excluding loading, initialization, warm-up, export and evaluation. Each scene has equal weight. Percentage savings are computed per scene before averaging. PSNR differences are DARESplat minus FastGS. Select a scene name to inspect its test render.",
    "单张 NVIDIA GeForce RTX 4090，随机种子 0，训练 30,000 次迭代，关闭 SkipGS。计时范围为同步训练循环，排除数据加载、初始化、预热、导出和评估。先计算各场景的节时百分比，再做等权平均。PSNR 差值为 DARESplat 减去 FastGS。点击场景名称可查看对应测试视角。",
  ],
  foot: ["Efficient 3D Gaussian Splatting Training", "高效三维高斯泼溅训练"],
  scene: ["Scene", "场景"],
  mean: ["Mean", "平均"],
  savings: ["Time saved", "节时比例"],
  allScenes: ["All scenes", "全部场景"],
  errVideo: ["Video unavailable.", "视频加载失败。"],
};
let zh = new URLSearchParams(location.search).get("lang") === "zh";
let scene = byId.bicycle,
  clip = scene,
  filter = "",
  filmId = "";
const t = (k) => words[k][+zh];
const fmt = (x, n = 2) => x.toFixed(n);
const signed = (x) => (x < 0 ? "−" : x > 0 ? "+" : "") + fmt(Math.abs(x), 3);
const icon = (id) => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>';
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const hero = $("heroVideo"),
  film = $("film"),
  cinema = $("cinema");
let shouldPlay = !motion.matches,
  inViewport = true,
  hasLoadedPair = false,
  request = 0;
const clock = (s) => "0:" + String(Math.floor(s || 0)).padStart(2, "0");
const tryPlay = (video) => {
  const promise = video.play();
  if (promise) promise.catch(updatePlay);
};
function updatePlay() {
  const key = hero.paused ? "play" : "pause";
  $("toggle").innerHTML = icon(key);
  $("toggle").setAttribute("aria-label", t(key));
  $("reel").classList.toggle("paused", hero.paused);
}
function syncPlayback() {
  if (shouldPlay && inViewport && !document.hidden && !cinema.open) tryPlay(hero);
  else hero.pause();
}
function updateClock() {
  const duration = hero.duration || 8,
    value = (1000 * (hero.currentTime || 0)) / duration;
  $("seek").value = value;
  $("seek").style.setProperty("--pos", value / 10 + "%");
  $("clock").textContent = clock(hero.currentTime) + " / " + clock(duration);
  $("seek").setAttribute("aria-valuetext", $("clock").textContent);
}
function activeButton(parent, key) {
  for (const button of parent.children) button.setAttribute("aria-pressed", button.dataset.id === key);
}
function setClip(id) {
  if (id !== clip.id) {
    clip = byId[id];
    hero.poster = "media/" + id + ".webp";
    hero.src = "media/" + id + ".mp4";
    hero.setAttribute("aria-label", clip.name);
    $("currentScene").textContent = clip.name;
    $("currentData").textContent = clip.dataset;
    activeButton($("reel"), id);
    updateClock();
    syncPlayback();
  }
  setPair(id);
}
for (const id of clips) {
  const s = byId[id],
    thumb = document.createElement("button");
  thumb.className = "thumb";
  thumb.dataset.id = id;
  thumb.innerHTML =
    '<img alt="" src="media/' +
    id +
    '-thumb.webp">' +
    s.name +
    '<span class="waves" aria-hidden="true"><i></i><i></i><i></i><i></i></span>';
  thumb.onclick = () => {
    setClip(id);
    const rect = thumb.getBoundingClientRect();
    if (rect.left < 0 || rect.right > innerWidth)
      thumb.scrollIntoView({ block: "nearest", inline: "center" });
  };
  $("reel").append(thumb);
  const b = document.createElement("button");
  b.dataset.id = id;
  b.textContent = s.name;
  b.onclick = () => showFilm(id);
  $("filmList").append(b);
}
activeButton($("reel"), clip.id);
hero.addEventListener("play", updatePlay);
hero.addEventListener("pause", updatePlay);
hero.addEventListener("timeupdate", updateClock);
hero.addEventListener("loadedmetadata", updateClock);
hero.onerror = () => {
  $("clock").textContent = t("errVideo");
  updatePlay();
};
$("toggle").onclick = () => {
  shouldPlay = hero.paused;
  syncPlayback();
};
$("seek").oninput = () => {
  if (hero.duration) hero.currentTime = (+$("seek").value * hero.duration) / 1000;
  updateClock();
};
function showFilm(id) {
  filmId = id;
  if (!cinema.open) {
    hero.pause();
    cinema.showModal();
  }
  film.poster = "media/" + id + ".webp";
  film.src = "media/" + id + ".mp4";
  const s = byId[id];
  $("filmHeading").textContent = s.name + "  ·  " + s.dataset;
  $("filmGain").textContent = zh
    ? "训练 " + fmt(s.daresplat.time) + " 秒，较 FastGS 节时 " + fmt(s.savedPct) + "%"
    : "Trained in " + fmt(s.daresplat.time) + " s · " + fmt(s.savedPct) + "% less time than FastGS";
  activeButton($("filmList"), id);
  tryPlay(film);
}
film.onended = () => showFilm(clips[(clips.indexOf(filmId) + 1) % clips.length]);
$("watch").onclick = $("expandVideo").onclick = () => showFilm(clip.id);
$("closeVideo").onclick = () => cinema.close();
cinema.onclick = (e) => {
  if (e.target === cinema) {
    const b = cinema.getBoundingClientRect();
    if (e.clientY < b.top || e.clientY > b.bottom || e.clientX < b.left || e.clientX > b.right)
      cinema.close();
  }
};
cinema.onclose = () => {
  film.pause();
  film.removeAttribute("src");
  film.load();
  syncPlayback();
};
document.addEventListener("visibilitychange", syncPlayback);
new IntersectionObserver((entries) => {
  inViewport = entries[0].isIntersecting;
  syncPlayback();
}).observe(hero);
const picker = $("scenePicker");
for (const name of Object.keys(datasets)) {
  const group = document.createElement("optgroup");
  group.label = name;
  for (const s of scenes.filter((s) => s.dataset === name)) group.append(new Option(s.name, s.id));
  picker.append(group);
}
function pairText() {
  const { fastgs: a, daresplat: b, pair, deltaPSNR, savedPct, testViews: n } = scene;
  $("sceneInfo").textContent = scene.name + "  /  " + scene.dataset;
  $("gain").textContent = fmt(savedPct) + "%";
  $("savingText").textContent = zh
    ? "训练节时，减少 " + fmt(a.time - b.time) + " 秒"
    : "less training time · " + fmt(a.time - b.time) + " s saved";
  $("viewId").textContent =
    t("view") + " " + String(pair.view).padStart(3, "0") + " · " + pair.width + " × " + pair.height;
  $("bars").innerHTML = [
    ["FastGS", a.time],
    ["DARESplat", b.time],
  ]
    .map(
      ([name, value], i) =>
        '<div class="barLabel"><span>' +
        name +
        "</span><b>" +
        fmt(value) +
        ' s</b></div><div class="bar ' +
        (i ? "ours" : "") +
        '" style="width:' +
        (value / a.time) * 100 +
        '%"></div>',
    )
    .join("");
  $("qtable").innerHTML =
    "<table><thead><tr><th>" +
    (zh ? "画质" : "Quality") +
    "</th><th>FastGS</th><th>DARESplat</th></tr></thead><tbody>" +
    [
      ["PSNR ↑", "psnr"],
      ["SSIM ↑", "ssim"],
      ["LPIPS ↓", "lpips"],
    ]
      .map(
        ([name, key]) =>
          "<tr><td>" + name + "</td><td>" + fmt(a[key], 3) + "</td><td>" + fmt(b[key], 3) + "</td></tr>",
      )
      .join("") +
    "</tbody></table>";
  $("viewCount").textContent = zh
    ? "指标为该场景 " + n + " 个测试视角的平均值，PSNR 变化为 " + signed(deltaPSNR) + " dB。"
    : "Averaged over " + n + " test views. PSNR change of " + signed(deltaPSNR) + " dB.";
  $("fast").alt = "FastGS · " + scene.name;
  $("dare").alt = "DARESplat · " + scene.name;
}
function setPair(id) {
  const changed = scene.id !== id;
  scene = byId[id];
  picker.value = id;
  if (!changed && hasLoadedPair) return;
  pairText();
  $("wipe").value = 50;
  setWipe();
  $("frame").style.aspectRatio = scene.pair.width + "/" + scene.pair.height;
  if (hasLoadedPair || $("frame").getBoundingClientRect().top < innerHeight) {
    pairObserver.disconnect();
    loadPair();
  }
}
async function loadPair() {
  const current = ++request,
    id = scene.id;
  hasLoadedPair = true;
  $("frame").setAttribute("aria-busy", "true");
  $("pairStatus").textContent = t("loading");
  try {
    const images = await Promise.all(
      ["fastgs", "daresplat"].map(async (key) => {
        const img = new Image();
        img.src = "media/pairs/" + id + "-" + key + ".webp";
        await img.decode();
        return img;
      }),
    );
    if (request !== current) return;
    $("fast").src = images[0].src;
    $("dare").src = images[1].src;
    await Promise.all([$("fast").decode(), $("dare").decode()]);
    if (request !== current) return;
    $("frame").setAttribute("aria-busy", "false");
    $("pairStatus").textContent = "";
  } catch (e) {
    if (request === current) {
      $("pairStatus").textContent = t("failed");
      hasLoadedPair = false;
    }
  }
}
const pairObserver = new IntersectionObserver(
  (entries) => {
    if (!hasLoadedPair && entries[0].isIntersecting) {
      pairObserver.disconnect();
      loadPair();
    }
  },
  { rootMargin: "320px" },
);
pairObserver.observe($("frame"));
picker.onchange = () => setPair(picker.value);
function setWipe() {
  $("frame").style.setProperty("--split", $("wipe").value + "%");
  $("wipe").setAttribute(
    "aria-valuetext",
    "FastGS " + Math.round(+$("wipe").value) + "%, DARESplat " + (100 - Math.round(+$("wipe").value)) + "%",
  );
}
$("wipe").oninput = setWipe;
function diagrams() {
  const row = (items) => '<div class="row">' + items + "</div>";
  const top = (k, n) => row("<strong>" + t(k) + "</strong><em>" + n + "</em>");
  const bottom = (l, r) => row("<small>" + t(l) + "</small><span>" + t(r) + "</span>");
  $("ivp").innerHTML =
    top("dens", "1 – 15,000") +
    row([4, 0, 3, 0, 2].map((n) => '<i class="' + (!n ? "off" : "") + '">' + n + "</i>").join("")) +
    bottom("radius", "positive");
  $("wad").innerHTML =
    top("refine", "15,001 – 30,000") +
    row('<i>g₁</i> + <i>g₂</i> + ··· + <i>gₖ</i> = <i class="sum">∑ gᵢ</i>') +
    bottom("grad", "once");
}
function table() {
  const list = filter ? scenes.filter((s) => s.dataset === filter) : scenes;
  const summary = filter ? datasets[filter] : overall;
  const row = (s, mean = false) =>
    "<tr><td>" +
    (mean ? t("mean") : '<button data-view="' + s.id + '">' + s.name + "</button>") +
    "</td><td>" +
    fmt(s.fastgs.time) +
    " s</td><td>" +
    fmt(s.daresplat.time) +
    " s</td><td>" +
    fmt(s.savedPct) +
    "%</td><td>" +
    fmt(s.fastgs.psnr, 3) +
    "</td><td>" +
    fmt(s.daresplat.psnr, 3) +
    "</td><td>" +
    signed(s.deltaPSNR) +
    "</td></tr>";
  $("resultsTable").innerHTML =
    "<table><thead><tr>" +
    [t("scene"), "FastGS", "DARESplat", t("savings"), "FastGS PSNR", "DARESplat PSNR", "Δ PSNR (dB)"]
      .map((k) => '<th scope="col">' + k + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    list.map((s) => row(s)).join("") +
    "</tbody><tfoot>" +
    row(summary, true) +
    "</tfoot></table>";
  activeButton($("filters"), filter);
}
for (const name of ["", ...Object.keys(datasets)]) {
  const b = document.createElement("button");
  b.dataset.id = name;
  b.textContent = name || t("allScenes");
  b.onclick = () => {
    filter = name;
    table();
  };
  $("filters").append(b);
}
$("resultsTable").onclick = (e) => {
  const id = e.target.dataset.view;
  if (id) {
    setPair(id);
    location.hash = "compare";
    $("compare").scrollIntoView();
    picker.focus({ preventScroll: true });
  }
};
function language() {
  document.documentElement.lang = zh ? "zh" : "en";
  $("lang").querySelector("span").textContent = zh ? "EN" : "中文";
  document.querySelectorAll("[data-t]").forEach((el) => (el.textContent = t(el.dataset.t)));
  document
    .querySelectorAll("[data-label]")
    .forEach((el) => el.setAttribute("aria-label", t(el.dataset.label)));
  $("filters").firstElementChild.textContent = t("allScenes");
  updatePlay();
  pairText();
  diagrams();
  table();
}
$("lang").onclick = () => {
  zh = !zh;
  language();
  const u = new URL(location.href);
  u.searchParams.set("lang", zh ? "zh" : "en");
  try {
    history.replaceState(null, "", u);
  } catch (e) {}
};
function menu(open) {
  if ($("nav").classList.contains("open") === open) return;
  $("nav").classList.toggle("open", open);
  $("mobileMenu").setAttribute("aria-expanded", open);
  $("mobileMenu").innerHTML = icon(open ? "close" : "menu");
}
$("mobileMenu").onclick = () => menu(!$("nav").classList.contains("open"));
document.addEventListener("click", (e) => {
  if (!e.target.closest("#mobileMenu")) menu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") menu(false);
});
const sections = [...document.querySelectorAll("main > section")];
function highlight() {
  const active =
    sections.filter((s) => s.getBoundingClientRect().top <= innerHeight * 0.33).pop() || sections[0];
  for (const link of $("nav").children) link.classList.toggle("active", link.hash === "#" + active.id);
}
document.addEventListener("scroll", highlight, { passive: true });
language();
highlight();
setWipe();
setPair(clip.id);
updateClock();
