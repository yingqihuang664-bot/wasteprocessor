"""FastAPI 服务：运行看板、图像上传检测、机器人在线调度演示、工艺仿真接口。

启动：
    python -m waste_sorting.cli serve --port 8000
接口：
    GET  /                     运行看板（outputs/dashboard.html）
    GET  /predict              图像上传检测页面
    GET  /api/health           健康检查
    GET  /api/metrics/vision   视觉评估指标
    GET  /api/plant            工艺仿真报告
    GET  /api/dataset          数据集元数据
    POST /api/predict          上传图像 → 检测 + 抓取点 + 抓取序列 + 标注图
    POST /api/simulate         调整入料量/机器人节拍 → 重新运行工艺仿真
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from ..config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, MATERIALS, PlantConfig, with_robot_recall
from ..config import CLASS_NAMES
from ..process.plant import run_plant_simulation
from ..process.robot import schedule_picks
from ..vision.bundle import load_inference_bundle
from ..vision.grasp import analyze_image_array, pil_to_rgb_array
from ..vision.predict import predict_pil
from ..vision.visualize import draw_detections

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class SimulateRequest(BaseModel):
    feed_tph: float = Field(default=50.0, gt=0, le=500)
    robot_capacity_picks_per_hour: float = Field(default=2400.0, gt=0, le=20000)
    use_vision_recall: bool = True
    composition: dict[str, float] | None = None
    robot_recall: dict[str, float] | None = None


class Runtime:
    def __init__(self, checkpoint: Path, data_dir: Path, output_dir: Path) -> None:
        self.checkpoint = checkpoint
        self.data_dir = data_dir
        self.output_dir = output_dir
        self._model = None
        self._classifier = None
        self._ckpt: dict[str, Any] | None = None

    def get_model(self):
        if self._model is None:
            if not self.checkpoint.exists():
                raise FileNotFoundError(f"模型权重不存在：{self.checkpoint}，请先运行 train 或 all")
            self._model, self._ckpt, self._classifier = load_inference_bundle(self.checkpoint)
        return self._model, self._ckpt, self._classifier


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _vision_recall(output_dir: Path) -> dict[str, float] | None:
    metrics = _read_json(output_dir / "metrics" / "vision_test.json")
    if not metrics:
        return None
    return {name: float(v["recall"]) for name, v in metrics.get("per_class", {}).items() if name in CLASS_NAMES}


PREDICT_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>图像上传检测 · 建筑垃圾智能分选</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--border:#e4e7ec;--text:#191919;--muted:#666;--accent:#257de0;--ok-bg:#e7f6ea;--ok:#006c10;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",-apple-system,sans-serif;line-height:1.6}
.wrap{max-width:1080px;margin:0 auto;padding:30px 20px 50px}
a{color:var(--accent);text-decoration:none}
h1{font-size:26px;margin:6px 0 4px}.sub{color:var(--muted);font-size:13px;margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-bottom:18px}
form{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}
label{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:4px}
input[type=number]{width:120px;padding:7px 9px;border:1px solid var(--border);border-radius:8px;font-size:13px}
input[type=file]{font-size:13px}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:9px 18px;font-size:14px;font-weight:600;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:820px){.grid{grid-template-columns:1fr}}
img.result{width:100%;border-radius:10px;border:1px solid var(--border);display:block}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;font-size:12px;color:var(--muted);padding:7px 8px;border-bottom:1px solid var(--border);white-space:nowrap}
td{padding:7px 8px;border-bottom:1px solid #f0f1f3;vertical-align:top}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:14px}
.tile{border:1px solid var(--border);border-radius:10px;padding:12px 14px}.tile .l{font-size:12px;color:var(--muted)}
.tile .v{font-size:24px;font-weight:700}.tile .s{font-size:12px;color:var(--muted)}
.flags{color:#7a5200}.msg{color:var(--muted);font-size:13px}.err{color:#b42318}
.badge{display:inline-block;background:var(--ok-bg);color:var(--ok);border-radius:999px;padding:1px 8px;font-size:12px;font-weight:600}
</style></head><body><div class="wrap">
<div style="display:flex;justify-content:space-between;align-items:center"><span style="font-size:12px;letter-spacing:.1em;color:var(--accent);font-weight:700">VISION · ROBOT SORTING</span><a href="/">← 返回运行看板</a></div>
<h1>图像上传检测与机器人抓取调度</h1>
<p class="sub">上传一张输送带图像（JPG / PNG），系统完成目标检测 → 抓取点估计 → 抓取优先级排序，并返回标注结果与抓取序列。</p>
<div class="card"><form id="f">
<label>图像文件<input type="file" id="file" name="file" accept="image/*" required></label>
<label>置信度阈值<input type="number" id="conf" name="conf_thresh" value="0.35" step="0.05" min="0.05" max="0.95"></label>
<label>机器人节拍（件/h）<input type="number" id="cap" name="capacity" value="2400" step="100" min="100"></label>
<label>调度窗口（s）<input type="number" id="hor" name="horizon" value="8" step="1" min="1"></label>
<button type="submit" id="btn">开始检测</button>
</form><p class="msg" id="msg" style="margin:12px 0 0">支持模型训练所用的 5 类物料：木材、塑料、纸板、石膏板、砖砼。</p></div>
<div id="out"></div>
</div>
<script>
const $ = id => document.getElementById(id);
$('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = $('file').files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  fd.append('conf_thresh', $('conf').value);
  fd.append('capacity', $('cap').value);
  fd.append('horizon', $('hor').value);
  $('btn').disabled = true; $('msg').className = 'msg'; $('msg').textContent = '正在推理与调度，请稍候…';
  try {
    const res = await fetch('/api/predict', {method: 'POST', body: fd});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || ('HTTP ' + res.status));
    render(data);
    $('msg').textContent = '完成：检测到 ' + data.detections.length + ' 个目标，生成 ' + data.schedule.picks.length + ' 个抓取动作。';
  } catch (err) {
    $('msg').className = 'msg err'; $('msg').textContent = '失败：' + err.message;
  } finally { $('btn').disabled = false; }
});
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function render(data){
  const s = data.schedule.summary;
  let h = '<div class="grid"><div class="card"><img class="result" src="' + data.annotated_image + '" alt="检测标注结果">' +
    '<p class="msg" style="margin:10px 0 0">圆形编号 = 抓取顺序，圆内十字 = 估计抓取点；灰色标签为未抓取/残余/异常目标。</p></div>' +
    '<div><div class="card"><h3 style="margin:0 0 8px;font-size:15px">调度摘要</h3><div class="tiles">' +
    tile('检测目标', data.detections.length, '含各类物料') + tile('抓取动作', s.num_picks, '上限 ' + s.max_picks + ' 件 / ' + s.horizon_seconds + ' s') +
    tile('异常拦截', s.num_blocked, '超大件 / 细长缠绕 / 重叠 / 低置信') + tile('残余 + 漏拣', s.num_residual + s.num_unpicked, '进入后端骨料线') + '</div></div>' +
    '<div class="card"><h3 style="margin:0 0 8px;font-size:15px">抓取序列</h3>' + pickTable(data.schedule.picks) + '</div></div></div>' +
    '<div class="card"><h3 style="margin:0 0 8px;font-size:15px">全部检测目标</h3>' + detTable(data.detections) + '</div>';
  $('out').innerHTML = h;
}
function tile(l, v, s){ return '<div class="tile"><div class="l">' + l + '</div><div class="v">' + v + '</div><div class="s">' + esc(s) + '</div></div>'; }
function pickTable(picks){
  if(!picks.length) return '<p class="msg">当前参数下没有可抓取目标。</p>';
  let r = '<table><thead><tr><th class="num">序</th><th>类别</th><th>去向</th><th class="num">执行时刻(s)</th><th class="num">置信度</th><th class="num">估算质量(kg)</th><th class="num">估算价值(元)</th></tr></thead><tbody>';
  for(const p of picks) r += '<tr><td class="num">' + p.pick_id + '</td><td>' + esc(p.class_zh) + '</td><td>' + esc(p.bin) + '</td><td class="num">' + p.execute_at_s.toFixed(2) + '</td><td class="num">' + p.score.toFixed(3) + '</td><td class="num">' + p.mass_kg.toFixed(2) + '</td><td class="num">' + p.value_cny.toFixed(2) + '</td></tr>';
  return r + '</tbody></table>';
}
function detTable(dets){
  if(!dets.length) return '<p class="msg">未检测到目标。</p>';
  let r = '<table><thead><tr><th>类别</th><th class="num">置信度</th><th class="num">质量估算(kg)</th><th>抓取点</th><th>异常标记</th><th>机器人目标</th></tr></thead><tbody>';
  for(const d of dets) r += '<tr><td>' + esc(d.class_zh) + '</td><td class="num">' + d.score.toFixed(3) + '</td><td class="num">' + d.mass_kg.toFixed(2) + '</td><td>(' + d.grasp[0].toFixed(0) + ', ' + d.grasp[1].toFixed(0) + ')</td><td class="flags">' + esc(d.flags.join('、') || '—') + '</td><td>' + (d.robot_target ? '<span class="badge">抓取</span>' : '残余') + '</td></tr>';
  return r + '</tbody></table>';
}
</script></body></html>
"""


def create_app(
    checkpoint: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> FastAPI:
    runtime = Runtime(
        Path(checkpoint) if checkpoint else DEFAULT_OUTPUT_DIR / "models" / "detector.pt",
        Path(data_dir) if data_dir else DEFAULT_DATA_DIR,
        Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR,
    )
    app = FastAPI(title="建筑垃圾智能分选处理系统", version="1.0.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        dashboard = runtime.output_dir / "dashboard.html"
        if dashboard.exists():
            return HTMLResponse(dashboard.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<meta charset='utf-8'><body style='font-family:sans-serif;padding:40px'>"
            "<h2>建筑垃圾智能分选处理系统</h2><p>尚未生成看板，请先运行 <code>python -m waste_sorting.cli all</code>，"
            "或前往 <a href='/predict'>/predict</a> 上传图像检测。</p></body>"
        )

    @app.get("/predict", response_class=HTMLResponse)
    def predict_page() -> HTMLResponse:
        return HTMLResponse(PREDICT_HTML)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "checkpoint": str(runtime.checkpoint),
            "checkpoint_exists": runtime.checkpoint.exists(),
            "classifier": str(runtime.checkpoint.with_name("classifier.pt")),
            "classifier_exists": runtime.checkpoint.with_name("classifier.pt").exists(),
            "classes": list(CLASS_NAMES),
            "data_dir": str(runtime.data_dir),
            "output_dir": str(runtime.output_dir),
        }

    @app.get("/api/metrics/vision")
    def vision_metrics() -> JSONResponse:
        data = _read_json(runtime.output_dir / "metrics" / "vision_test.json")
        if data is None:
            raise HTTPException(status_code=404, detail="尚无视觉评估结果，请先运行 evaluate 或 all")
        return JSONResponse(data)

    @app.get("/api/plant")
    def plant_report() -> JSONResponse:
        data = _read_json(runtime.output_dir / "plant_report.json")
        if data is None:
            raise HTTPException(status_code=404, detail="尚无工艺仿真结果，请先运行 simulate 或 all")
        return JSONResponse(data)

    @app.get("/api/dataset")
    def dataset_meta() -> JSONResponse:
        data = _read_json(runtime.data_dir / "dataset.json")
        if data is None:
            raise HTTPException(status_code=404, detail="尚无数据集元数据")
        return JSONResponse(data)

    @app.post("/api/predict")
    async def api_predict(
        file: UploadFile = File(...),
        conf_thresh: float = Form(0.35),
        capacity: float = Form(2400.0),
        horizon: float = Form(8.0),
    ) -> JSONResponse:
        if not 0.01 <= conf_thresh <= 0.99:
            raise HTTPException(status_code=422, detail="conf_thresh 需在 [0.01, 0.99] 之间")
        if capacity <= 0 or horizon <= 0:
            raise HTTPException(status_code=422, detail="capacity 与 horizon 必须大于 0")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传文件为空")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="图像文件过大（上限 15 MB）")
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="无法解析图像，请上传 JPG/PNG 文件")
        # 过大的图像等比缩小，避免 CPU 推理过慢
        if max(image.size) > 1600:
            ratio = 1600.0 / max(image.size)
            image = image.resize((int(image.width * ratio), int(image.height * ratio)), Image.LANCZOS)
        try:
            model, ckpt, classifier = runtime.get_model()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        input_size = int(ckpt["input_size"])
        pred = predict_pil(
            model, image, input_size=input_size, conf_thresh=conf_thresh,
            classifier=classifier, classifier_crop_size=classifier.config.crop_size if classifier else None,
        )
        detections = analyze_image_array(pil_to_rgb_array(image), pred, low_conf=max(0.45, conf_thresh + 0.1))
        schedule = schedule_picks(detections, capacity_picks_per_hour=capacity, horizon_seconds=horizon, min_confidence=conf_thresh)
        annotated = draw_detections(
            image, detections, picks=schedule["picks"],
            title=f"检测 {len(detections)} 个目标 · 抓取 {len(schedule['picks'])} 件 · 异常 {len(schedule['blocked'])} 项",
        )
        buf = io.BytesIO()
        annotated.save(buf, format="JPEG", quality=90)
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return JSONResponse({
            "filename": file.filename or "upload.jpg",
            "image_size": list(image.size),
            "input_size": input_size,
            "conf_thresh": conf_thresh,
            "detections": detections,
            "schedule": schedule,
            "annotated_image": data_uri,
        })

    @app.post("/api/simulate")
    def api_simulate(req: SimulateRequest) -> JSONResponse:
        cfg = PlantConfig(feed_tph=float(req.feed_tph), robot_capacity_picks_per_hour=float(req.robot_capacity_picks_per_hour))
        if req.composition is not None:
            unknown = set(req.composition) - set(cfg.composition)
            if unknown:
                raise HTTPException(status_code=422, detail=f"未知物料：{sorted(unknown)}")
            merged = dict(cfg.composition)
            merged.update({k: float(v) for k, v in req.composition.items()})
            cfg.composition = merged
        if req.use_vision_recall:
            recall = _vision_recall(runtime.output_dir)
            if recall:
                cfg = with_robot_recall(cfg, recall)
        if req.robot_recall is not None:
            cfg = with_robot_recall(cfg, {k: float(v) for k, v in req.robot_recall.items() if k in cfg.robot_recall})
        try:
            cfg.validate()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        sim = run_plant_simulation(cfg)
        return JSONResponse({"kpis": sim["kpis"], "products": sim["products"], "balance": sim["balance"],
                             "equipment": sim["equipment"], "robot_recall_used": sim["robot_recall_used"]})

    return app


app = create_app()
