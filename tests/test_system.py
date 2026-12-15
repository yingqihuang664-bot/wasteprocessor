"""核心模块测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waste_sorting.config import CLASS_NAMES, MATERIALS, PlantConfig, material_mass_kg, typical_item_mass_kg, with_robot_recall
from waste_sorting.data.dataset import DetectionDataset
from waste_sorting.data.synthetic import generate_dataset, generate_scene
from waste_sorting.data.yolo import import_yolo_split
from waste_sorting.process.plant import run_plant_simulation
from waste_sorting.process.robot import schedule_picks
from waste_sorting.vision.box_ops import giou_loss, nms, nms_per_class
from waste_sorting.vision.classifier import (
    CropClassifier, CropClassifierConfig, CropDataset, classify_boxes, load_classifier,
    reclassify_detections, train_classifier,
)
from waste_sorting.vision.grasp import analyze_detection, estimate_grasp_point, mark_overlaps
from waste_sorting.vision.loss import fcos_loss
from waste_sorting.vision.model import FCOSLite, ModelConfig
from waste_sorting.vision.postprocess import decode_predictions


class TestConfigAndUnits(unittest.TestCase):
    def test_material_mass_positive(self):
        for name in CLASS_NAMES:
            self.assertGreater(material_mass_kg(name, 5000.0, image_width_px=448), 0)
            self.assertGreater(typical_item_mass_kg(name), 0)
        self.assertFalse(MATERIALS["brick_concrete"].robot_target)
        self.assertTrue(MATERIALS["plastic"].robot_target)

    def test_plant_config_validation(self):
        cfg = PlantConfig()
        cfg.validate()
        bad = PlantConfig(composition={"wood": 0.5})
        with self.assertRaises(ValueError):
            bad.validate()


class TestDataset(unittest.TestCase):
    def test_scene_and_annotations(self):
        img, objs = generate_scene(seed=7, width=448, height=448)
        self.assertEqual(img.size, (448, 448))
        self.assertGreaterEqual(len(objs), 3)
        for o in objs:
            self.assertIn(o["class"], CLASS_NAMES)
            x, y, w, h = o["bbox"]
            self.assertGreater(w, 5)
            self.assertGreater(h, 5)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 448 + 1e-6)
            self.assertLessEqual(y + h, 448 + 1e-6)
            gx, gy = o["grasp"]
            self.assertTrue(x <= gx <= x + w and y <= gy <= y + h)

    def test_generate_dataset_structure_and_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_dataset(tmp, num_train=4, num_val=2, num_test=2, image_size=320, seed=11)
            self.assertEqual(summary["counts"], {"train": 4, "val": 2, "test": 2})
            ann = json.loads((Path(tmp) / "annotations" / "train.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ann["images"]), 4)
            label_lines = sum(
                1 for p in (Path(tmp) / "labels" / "train").glob("*.txt")
                for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
            )
            self.assertEqual(label_lines, len(ann["annotations"]))
            ds = DetectionDataset(tmp, "train", input_size=320, augment=True, seed=1)
            self.assertEqual(len(ds), 4)
            sample = ds[0]
            self.assertEqual(sample["image"].shape, (3, 320, 320))
            self.assertEqual(sample["boxes"].ndim, 2)
            self.assertEqual(sample["boxes"].shape[1], 4)
            if len(sample["boxes"]):
                self.assertTrue(bool((sample["boxes"][:, [2, 3]] >= sample["boxes"][:, [0, 1]]).all()))
            with self.assertRaises(FileExistsError):
                generate_dataset(tmp, num_train=1, num_val=1, num_test=1, overwrite=False)

    def test_import_yolo_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            generate_dataset(src, num_train=3, num_val=1, num_test=1, image_size=320, seed=3)
            summary = import_yolo_split(src / "images" / "train", src / "labels" / "train", Path(tmp) / "out", split="train")
            self.assertEqual(summary["num_images"], 3)
            self.assertEqual(summary["classes"], json.loads((src / "dataset.json").read_text(encoding="utf-8"))["splits"]["train"]["classes"])
            ds = DetectionDataset(Path(tmp) / "out", "train", input_size=320)
            self.assertEqual(len(ds), 3)
            ann = json.loads((Path(tmp) / "out" / "annotations" / "train.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ann["annotations"]), summary["num_objects"])
            for a in ann["annotations"]:
                x, y, w, h = a["bbox"]
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + w, 320 + 1e-6)
                self.assertLessEqual(y + h, 320 + 1e-6)


class TestVisionModel(unittest.TestCase):
    def test_forward_decode_loss_backward(self):
        torch.manual_seed(0)
        model = FCOSLite(ModelConfig(num_classes=len(CLASS_NAMES), width=16, fpn_channels=32))
        images = torch.randn(2, 3, 320, 320)
        outputs = model(images)
        self.assertEqual(len(outputs["cls"]), 3)
        self.assertEqual(outputs["cls"][0].shape, (2, len(CLASS_NAMES), 40, 40))
        self.assertEqual(outputs["reg"][1].shape, (2, 4, 20, 20))
        self.assertEqual(outputs["cls"][2].shape[2:], (10, 10))

        boxes = [torch.tensor([[40.0, 50.0, 120.0, 130.0], [150.0, 160.0, 230.0, 250.0]]),
                 torch.tensor([[60.0, 60.0, 100.0, 100.0]])]
        labels = [torch.tensor([0, 3]), torch.tensor([1])]
        out = fcos_loss(outputs, boxes, labels)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertGreater(out["num_pos"], 0)
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)

        dets = decode_predictions(outputs, input_size=320, score_thresh=0.0, max_detections=10)
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0]["boxes"].shape[1], 4)

    def test_nms_and_giou(self):
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        keep = nms(boxes, scores, 0.5)
        self.assertEqual(keep.tolist(), [0, 2])
        labels = torch.tensor([0, 0, 1])
        keep_cls = nms_per_class(boxes, scores, labels, 0.5)
        self.assertEqual(sorted(keep_cls.tolist()), [0, 2])
        self.assertAlmostEqual(float(giou_loss(boxes[:1], boxes[:1])), 0.0, places=5)
        self.assertGreater(float(giou_loss(boxes[:1], boxes[2:3])), 1.0)  # 不相交且1-IoU=1，GIoU<0

    def test_eval_boxes_scaled_to_original_coordinates(self):
        from waste_sorting.vision.evaluate import scale_boxes_to_original

        boxes = torch.tensor([[40.0, 20.0, 120.0, 100.0]])  # 320 输入坐标系
        out = scale_boxes_to_original(boxes, (448, 448), 320)
        self.assertTrue(torch.allclose(out, boxes * (448.0 / 320.0)))
        # 评估用的真值框与预测框必须处于同一坐标系，否则 AP 会被错误地算成 0
        from waste_sorting.vision.evaluate import compute_detection_metrics

        pred = {1: {"boxes": out, "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}}
        gt = {1: {"boxes": out.clone(), "labels": torch.tensor([0])}}
        m = compute_detection_metrics(pred, gt, conf_thresh=0.5)
        self.assertAlmostEqual(m["map50"], 1.0, places=6)
        self.assertEqual(m["tp"], 1)

    def test_save_and_load_checkpoint(self):
        from waste_sorting.vision.train import load_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            model = FCOSLite(ModelConfig(num_classes=5, width=16, fpn_channels=32))
            path = Path(tmp) / "m.pt"
            torch.save({"model_state": model.state_dict(), "model_config": model.config.to_dict(),
                        "classes": list(CLASS_NAMES), "input_size": 320, "epoch": 1}, path)
            loaded, ckpt = load_checkpoint(path)
            self.assertEqual(int(ckpt["input_size"]), 320)
            x = torch.randn(1, 3, 320, 320)
            model.eval(); loaded.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(x)["cls"][0], loaded(x)["cls"][0], atol=1e-5))


class TestCropClassifier(unittest.TestCase):
    def test_forward_classify_and_reclassify(self):
        torch.manual_seed(0)
        clf = CropClassifier(CropClassifierConfig(num_classes=5, crop_size=64, width=16))
        logits = clf(torch.randn(3, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (3, 5))
        # 深色背景 + 两个浅色矩形
        img = Image.new("RGB", (300, 200), (40, 42, 46))
        d = ImageDraw.Draw(img)
        d.rectangle([30, 40, 120, 150], fill=(200, 170, 120))
        d.rectangle([180, 50, 270, 140], fill=(60, 140, 220))
        boxes = [[30, 40, 120, 150], [180, 50, 270, 140]]
        cls = classify_boxes(img, boxes, clf, crop_size=64)
        self.assertEqual(len(cls), 2)
        for c in cls:
            self.assertEqual(len(c["probs"]), 5)
            self.assertAlmostEqual(sum(c["probs"]), 1.0, places=3)
        det = {"boxes": torch.tensor(boxes, dtype=torch.float32), "scores": torch.tensor([0.9, 0.8]),
               "labels": torch.zeros(2, dtype=torch.long)}
        out = reclassify_detections(img, det, clf, score_thresh=0.0, max_detections=10)
        self.assertEqual(out["boxes"].shape[0], 2)
        self.assertTrue(bool((out["scores"][:-1] >= out["scores"][1:]).all()))
        out2 = reclassify_detections(img, det, clf, score_thresh=0.999, max_detections=10)
        self.assertEqual(out2["boxes"].shape[0], 0)

    def test_train_classifier_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate_dataset(Path(tmp) / "data", num_train=8, num_val=4, num_test=2, image_size=256, seed=9)
            ds = CropDataset(Path(tmp) / "data", "train", crop_size=48, augment=True, seed=1)
            self.assertGreater(len(ds), 0)
            x, y = ds[0]
            self.assertEqual(tuple(x.shape), (3, 48, 48))
            self.assertTrue(0 <= y < 5)
            out = Path(tmp) / "classifier.pt"
            res = train_classifier(Path(tmp) / "data", out, epochs=1, batch_size=16, crop_size=48, width=16, seed=1)
            self.assertTrue(out.exists())
            self.assertIn("best_val_acc", res)
            clf, ckpt = load_classifier(out)
            self.assertEqual(clf.config.crop_size, 48)
            self.assertEqual(len(ckpt["classes"]), 5)


class TestPlantSimulation(unittest.TestCase):
    def test_mass_balance_and_routing(self):
        cfg = PlantConfig()
        sim = run_plant_simulation(cfg)
        self.assertTrue(sim["balance"]["closed"])
        self.assertAlmostEqual(sim["balance"]["products_tph"], cfg.feed_tph, places=4)
        self.assertAlmostEqual(sum(p["tph"] for p in sim["products"].values()), cfg.feed_tph, places=3)
        # 塑料回收料只含塑料；石膏仓只含石膏；废金属只含铁
        self.assertAlmostEqual(sim["products"]["plastic_bin"]["composition_pct"]["plastic"], 100.0, places=3)
        self.assertAlmostEqual(sim["products"]["gypsum_bin"]["composition_pct"]["gypsum"], 100.0, places=3)
        self.assertAlmostEqual(sim["products"]["recovered_metal"]["composition_pct"]["ferrous"], 100.0, places=3)
        # 所有产品流非负
        for p in sim["products"].values():
            self.assertGreaterEqual(p["tph"], 0.0)
        # 机器人节拍始终不超过上限
        robot = sim["equipment"]["robot"]
        self.assertLessEqual(robot["picks_total_per_hour"], cfg.robot_capacity_picks_per_hour + 1e-6)
        self.assertEqual(json.loads(json.dumps(sim))["balance"]["closed"], True)

    def test_screening_fractions(self):
        # 极端组成：全部为 250–450 mm 的砖砼 → 机器人不抓取，全部进入骨料线
        cfg = PlantConfig(
            feed_tph=20.0,
            composition={"wood": 0.0, "plastic": 0.0, "cardboard": 0.0, "gypsum": 0.0, "brick_concrete": 1.0, "ferrous": 0.0},
            size_distribution={
                "wood": [0, 1, 0, 0], "plastic": [0, 1, 0, 0], "cardboard": [0, 1, 0, 0],
                "gypsum": [0, 1, 0, 0], "brick_concrete": [0, 1, 0, 0], "ferrous": [0, 1, 0, 0],
            },
        )
        sim = run_plant_simulation(cfg)
        self.assertAlmostEqual(sim["equipment"]["robot"]["feed_tph"], 20.0, places=4)
        self.assertAlmostEqual(sim["products"]["recycled_aggregate"]["tph"], 20.0 * (1 - cfg.crusher_dust), places=4)
        self.assertEqual(sim["equipment"]["robot"]["picks_total_per_hour"], 0)
        self.assertAlmostEqual(sim["products"]["dust_loss"]["tph"], 20.0 * cfg.crusher_dust, places=4)

    def test_robot_capacity_and_recall_effect(self):
        cfg = PlantConfig(feed_tph=80.0, robot_capacity_picks_per_hour=1500.0)
        sim = run_plant_simulation(cfg)
        robot = sim["equipment"]["robot"]
        self.assertEqual(robot["picks_total_per_hour"], 1500)
        # 最高优先级的塑料应被优先满足
        self.assertEqual(robot["picks_by_class_per_hour"]["plastic"], round(robot["target_items_per_hour"]["plastic"] * cfg.robot_recall["plastic"]))
        self.assertTrue(sim["balance"]["closed"])

        better = with_robot_recall(cfg, {"wood": 0.95, "plastic": 0.95, "cardboard": 0.95, "gypsum": 0.95})
        sim2 = run_plant_simulation(better)
        self.assertGreaterEqual(sim2["kpis"]["gypsum_removed_from_aggregate_pct"], sim["kpis"]["gypsum_removed_from_aggregate_pct"])


class TestRobotScheduler(unittest.TestCase):
    @staticmethod
    def _det(cls, x, score=0.9, flags=None, value=10.0):
        mat = MATERIALS[cls]
        return {
            "class": cls, "class_zh": mat.zh, "score": score, "box": [x, x, x + 80, x + 80],
            "grasp": [x + 40, x + 40], "mass_kg": 1.0, "value_cny": value,
            "robot_target": mat.robot_target, "priority": mat.priority, "bin": mat.bin_name, "flags": flags or [],
        }

    def test_priority_capacity_and_order(self):
        dets = [
            self._det("wood", 10, value=50), self._det("plastic", 100, value=50),
            self._det("gypsum", 200, value=5), self._det("brick_concrete", 300),
            self._det("plastic", 400, score=0.9, flags=["超大件"]),
            self._det("cardboard", 500, value=20),
        ]
        res = schedule_picks(dets, capacity_picks_per_hour=3600, horizon_seconds=2.0, min_confidence=0.35)
        # 2 秒 × 1 件/秒 = 2 件上限；优先级：塑料 > 木材 > 纸板 > 石膏
        self.assertEqual(res["summary"]["max_picks"], 2)
        self.assertEqual({p["class"] for p in res["picks"]}, {"wood", "plastic"})
        # 执行顺序按皮带方向：x 大的塑料先到达抓取位
        self.assertEqual([p["class"] for p in res["picks"]], ["plastic", "wood"])
        self.assertEqual(res["picks"][0]["execute_at_s"], 1.0)
        # 超大件进入 blocked，砖砼进入 residual，石膏因节拍不足进入 unpicked
        self.assertEqual(len(res["blocked"]), 1)
        self.assertEqual(len(res["residual"]), 1)
        self.assertEqual(len(res["unpicked"]), 2)
        self.assertLessEqual(len(res["picks"]), res["summary"]["max_picks"])

    def test_blocking_low_confidence(self):
        res = schedule_picks([self._det("wood", 10, score=0.2)], capacity_picks_per_hour=3600, horizon_seconds=5)
        self.assertEqual(len(res["picks"]), 0)
        self.assertEqual(len(res["blocked"]), 1)


class TestGrasp(unittest.TestCase):
    def test_grasp_on_simple_shape(self):
        arr = np.full((200, 200, 3), 40, dtype=np.uint8)
        arr[60:140, 70:150] = (220, 220, 210)  # 浅色板状目标
        info = estimate_grasp_point(arr, [70, 60, 150, 140])
        gx, gy = info["grasp"]
        self.assertTrue(70 <= gx <= 150 and 60 <= gy <= 140)
        self.assertGreater(info["coverage"], 0.7)

    def test_analyze_and_overlap_flags(self):
        arr = np.full((448, 448, 3), 40, dtype=np.uint8)
        arr[100:260, 100:300] = (190, 150, 100)
        d = analyze_detection(arr, [100, 100, 300, 260], "wood", 0.9)
        self.assertTrue(d["robot_target"])
        self.assertGreater(d["mass_kg"], 0.0)
        self.assertEqual(d["bin"], "木料仓")
        d2 = analyze_detection(arr, [100, 100, 300, 260], "wood", 0.9)
        mark_overlaps([d, d2])
        self.assertIn("重叠/疑似重复", d["flags"])
        blocked = schedule_picks([d], capacity_picks_per_hour=3600, horizon_seconds=5)
        self.assertEqual(len(blocked["picks"]), 0)
        self.assertEqual(len(blocked["blocked"]), 1)


class TestWebAPI(unittest.TestCase):
    def test_health_simulate_and_predict(self):
        try:
            from fastapi.testclient import TestClient
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"fastapi TestClient 不可用：{exc}")
        from waste_sorting.web.app import create_app

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            generate_dataset(tmp_path / "data", num_train=2, num_val=1, num_test=1, image_size=320, seed=5)
            model = FCOSLite(ModelConfig(num_classes=5, width=16, fpn_channels=32))
            ckpt = tmp_path / "detector.pt"
            torch.save({"model_state": model.state_dict(), "model_config": model.config.to_dict(),
                        "classes": list(CLASS_NAMES), "input_size": 320, "epoch": 1}, ckpt)
            app = create_app(checkpoint=ckpt, data_dir=tmp_path / "data", output_dir=tmp_path / "out")
            client = TestClient(app)
            r = client.get("/api/health")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["status"], "ok")

            r = client.post("/api/simulate", json={"feed_tph": 40, "robot_capacity_picks_per_hour": 1800, "use_vision_recall": False})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body["balance"]["closed"])
            self.assertAlmostEqual(body["kpis"]["feed_tph"], 40.0, places=3)
            self.assertEqual(body["kpis"]["robot_picks_per_hour"], 1800)
            self.assertEqual(client.post("/api/simulate", json={"feed_tph": -1}).status_code, 422)

            img_path = tmp_path / "data" / "images" / "test" / "test_00000.jpg"
            with img_path.open("rb") as f:
                r = client.post("/api/predict", files={"file": ("test.jpg", f, "image/jpeg")},
                                data={"conf_thresh": 0.3, "capacity": 2400, "horizon": 4})
            self.assertEqual(r.status_code, 200, r.text[:300])
            payload = r.json()
            self.assertIn("detections", payload)
            self.assertIn("annotated_image", payload)
            self.assertTrue(payload["annotated_image"].startswith("data:image/jpeg;base64,"))
            r = client.post("/api/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
            self.assertEqual(r.status_code, 400)
            self.assertEqual(client.get("/predict").status_code, 200)


if __name__ == "__main__":
    unittest.main()
