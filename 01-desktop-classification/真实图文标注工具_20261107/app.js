let data = null;
let saved = {};
let current = 0;
let image = null;
let dragStart = null;
let draftBox = null;
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const $ = (id) => document.getElementById(id);

async function loadData() {
  const pre = await (await fetch("/annotations/prelabels.json")).json();
  const state = await (await fetch("/annotations/state.json")).json();
  data = pre;
  saved = state.annotations || {};
  const select = $("type");
  select.innerHTML = "";
  for (const category of data.categories) {
    const option = document.createElement("option");
    option.value = category.id;
    option.textContent = category.name;
    select.appendChild(option);
  }
  const jump = $("jump");
  jump.innerHTML = "";
  data.images.forEach((entry, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${index + 1}. ${entry.image_id}`;
    jump.appendChild(option);
  });
  render();
}

function entryKey(entry) {
  return entry.image_id;
}

function currentAnnotation() {
  const entry = data.images[current];
  return saved[entryKey(entry)] || { box: null, type: null, uncertain: false, note: "" };
}

function draw() {
  const entry = data.images[current];
  const annotation = currentAnnotation();
  ctx.clearRect(0, 0, 440, 440);
  if (image) ctx.drawImage(image, 0, 0, 440, 440);
  ctx.lineWidth = 2;
  for (const candidate of entry.candidates) {
    strokeBox(candidate.bbox_xyxy, "rgba(70,170,255,.85)", "rgba(70,170,255,.25)");
  }
  const boxes = annotation.box ? [annotation.box] : [];
  const active = draftBox ? [draftBox] : boxes;
  for (const box of active) strokeBox(box, "rgba(255,140,60,1)", "rgba(255,140,60,.18)");
  $("annotation").textContent = JSON.stringify(
    { image_id: entry.image_id, ...annotation },
    null,
    2,
  );
}

function strokeBox(box, line, fill) {
  ctx.strokeStyle = line;
  ctx.fillStyle = fill;
  const [x0, y0, x1, y1] = box;
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);
}

function setBox(box) {
  const annotation = currentAnnotation();
  annotation.box = box;
  saved[entryKey(data.images[current])] = annotation;
  draw();
}

canvas.addEventListener("mousedown", (event) => {
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(440, (event.clientX - rect.left) * 440 / rect.width));
  const y = Math.max(0, Math.min(440, (event.clientY - rect.top) * 440 / rect.height));
  dragStart = [x, y];
  draftBox = [x, y, x, y];
});

canvas.addEventListener("mousemove", (event) => {
  if (!dragStart || !draftBox) return;
  const rect = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(440, (event.clientX - rect.left) * 440 / rect.width));
  const y = Math.max(0, Math.min(440, (event.clientY - rect.top) * 440 / rect.height));
  draftBox = [
    Math.min(dragStart[0], x),
    Math.min(dragStart[1], y),
    Math.max(dragStart[0], x),
    Math.max(dragStart[1], y),
  ];
  draw();
});

canvas.addEventListener("mouseup", () => {
  if (draftBox) {
    const box = draftBox;
    draftBox = null;
    dragStart = null;
    setBox(box[2] - box[0] < 4 || box[3] - box[1] < 4 ? null : box);
  }
});

function fillControls() {
  const annotation = currentAnnotation();
  $("type").value = annotation.type || "";
  $("uncertain").checked = Boolean(annotation.uncertain);
  $("note").value = annotation.note || "";
}

function collectControls() {
  const annotation = currentAnnotation();
  annotation.type = $("type").value || null;
  annotation.uncertain = $("uncertain").checked;
  annotation.note = $("note").value;
  saved[entryKey(data.images[current])] = annotation;
}

async function loadImage() {
  collectControls();
  const entry = data.images[current];
  $("index").textContent = `${current + 1} / ${data.images.length}`;
  $("jump").value = String(current);
  $("summary").textContent = `${entry.image_id} · ${entry.source_dir} · 候选框 ${entry.candidates.length} 个`;
  image = new Image();
  image.onload = () => { fillControls(); draw(); };
  image.src = entry.image_url;
}

function move(delta) {
  collectControls();
  current = (current + delta + data.images.length) % data.images.length;
  loadImage();
}

$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("jump").onchange = (event) => { collectControls(); current = Number(event.target.value); loadImage(); };
$("type").onchange = collectControls;
$("uncertain").onchange = collectControls;
$("note").oninput = collectControls;
$("clear-box").onclick = () => setBox(null);
$("use-candidate").onclick = () => {
  const candidate = data.images[current].candidates[0];
  if (candidate) setBox(candidate.bbox_xyxy);
};
$("save").onclick = async () => {
  collectControls();
  $("status").className = "";
  $("status").textContent = "保存中…";
  const response = await fetch("/annotations/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ annotations: saved }),
  });
  if (response.ok) {
    $("status").className = "saved";
    $("status").textContent = "已保存";
  } else {
    $("status").className = "error";
    $("status").textContent = "保存失败";
  }
};

loadData();
