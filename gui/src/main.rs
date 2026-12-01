//! mcx-view: look at a session of photos/ without the microscope.
//! Frames at their stage positions or at the poses a stitch solved (results/<run>/poses_<method>.json), pairs
//! (green: used, red: rejected), objects found on each frame (entities_fNNNN.json), the overlap map of a draft
//! (overlap_map.json). Drag to pan, wheel to zoom, Home or double click to fit, hover a frame for its numbers.
//!
//!     cargo run --release -- ../photos

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, Vec2};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn main() -> eframe::Result<()> {
    let root = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(default_root);
    let opts = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([1400.0, 900.0]), ..Default::default() };
    eframe::run_native("mcx-view", opts, Box::new(move |_cc| Ok(Box::new(App::new(root)))))
}

fn default_root() -> PathBuf {
    for p in ["photos", "../photos"] {
        if Path::new(p).is_dir() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from("photos")
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn xy(v: &Value) -> [f64; 2] {
    [f(&v[0]), f(&v[1])]
}

struct Frame {
    name: String,
    stem: String,
    xy: [f64; 2],
    meta: Value,
    json: Value,
    size: [f64; 2], // W, H full resolution px
    tex: Option<TextureHandle>,
    tried: bool,
}

struct Ent {
    kind: String,
    bbox: [f64; 4],
    poly: Vec<[f64; 2]>,
    centroid: [f64; 2],
    id: i64,
}

struct Pair {
    i: usize,
    j: usize,
    ok: bool,
    ncc: f64,
}

struct Poses {
    p: Vec<[f64; 2]>,
    pairs: Vec<Pair>,
}

struct Session {
    dir: PathBuf,
    info: Value,
    frames: Vec<Frame>,
    m: [[f64; 2]; 2],
    runs: Vec<String>,
    poses: HashMap<String, Poses>,
    ents: HashMap<String, Vec<Ent>>,
    overlap: Option<Value>,
}

impl Session {
    fn open(dir: &Path) -> Option<Session> {
        let info = read_json(&dir.join("session.json"))?;
        let mut m = [[1.0, 0.0], [0.0, 1.0]];
        if let Some(mm) = info["optics"]["M"].as_array() {
            for r in 0..2 {
                for c in 0..2 {
                    m[r][c] = f(&mm[r][c]);
                }
            }
        }
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map_or(false, |e| e == "json") && p.file_name().map_or(false, |n| n.to_string_lossy().starts_with('f') && n != "session.json"))
            .collect();
        names.sort();
        let frames = names.iter().filter_map(|p| {
            let j = read_json(p)?;
            let meta = j["meta"].clone();
            let stem = p.file_stem()?.to_string_lossy().to_string();
            Some(Frame { name: format!("{stem}.jpg"), stem, xy: xy(&j["xy_um"]), size: [f(&meta["w"]).max(1.0), f(&meta["h"]).max(1.0)], meta, json: j, tex: None, tried: false })
        }).collect();
        let mut runs: Vec<String> = std::fs::read_dir(dir.join("results")).map(|rd| rd.filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
        runs.sort();
        let mut s = Session { dir: dir.to_path_buf(), info, frames, m, runs, poses: HashMap::new(), ents: HashMap::new(), overlap: None };
        if let Some(r) = s.runs.last().cloned() {
            s.load_run(&r);
        }
        Some(s)
    }

    fn load_run(&mut self, run: &str) {
        self.poses.clear();
        self.ents.clear();
        let d = self.dir.join("results").join(run);
        let Ok(rd) = std::fs::read_dir(&d) else { return };
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(j) = read_json(&e.path()) else { continue };
            if let Some(method) = name.strip_prefix("poses_").and_then(|n| n.strip_suffix(".json")) {
                let p = j["P"].as_array().map(|a| a.iter().map(xy).collect()).unwrap_or_default();
                let pairs = j["pairs"].as_array().map(|a| a.iter().map(|q| Pair {
                    i: f(&q["i"]) as usize, j: f(&q["j"]) as usize, ok: q["ok"].as_bool().unwrap_or(false), ncc: f(&q["ncc"]),
                }).collect()).unwrap_or_default();
                self.poses.insert(method.to_string(), Poses { p, pairs });
            } else if let Some(stem) = name.strip_prefix("entities_").and_then(|n| n.strip_suffix(".json")) {
                let v = j["entities"].as_array().map(|a| a.iter().map(|q| Ent {
                    kind: q["kind"].as_str().unwrap_or("?").to_string(),
                    bbox: [f(&q["bbox"][0]), f(&q["bbox"][1]), f(&q["bbox"][2]), f(&q["bbox"][3])],
                    poly: q["poly"].as_array().map(|a| a.iter().map(xy).collect()).unwrap_or_default(),
                    centroid: xy(&q["centroid"]), id: q["id"].as_i64().unwrap_or(-1),
                }).collect()).unwrap_or_default();
                self.ents.insert(stem.to_string(), v);
            } else if name == "overlap_map.json" {
                self.overlap = Some(j);
            }
        }
    }

    /// stage µm -> canvas px (the camera's orientation), relative to the first frame
    fn s2c(&self, s: [f64; 2]) -> [f64; 2] {
        let s0 = self.frames.first().map_or([0.0, 0.0], |f| f.xy);
        let d = [s[0] - s0[0], s[1] - s0[1]];
        [self.m[0][0] * d[0] + self.m[0][1] * d[1], self.m[1][0] * d[0] + self.m[1][1] * d[1]]
    }
}

struct App {
    root: PathBuf,
    names: Vec<String>,
    filter: String,
    cur: Option<Session>,
    run: String,
    layout: String,
    centre: [f64; 2],
    zoom: f64,
    opacity: f32,
    show: [bool; 6], // images, outlines, numbers, pairs, objects, overlap map
    fit_next: bool,
    status: String,
}

const KIND: [(&str, Color32); 4] = [
    ("cross", Color32::from_rgb(40, 115, 255)),
    ("crystal", Color32::from_rgb(0, 215, 60)),
    ("dirt", Color32::from_rgb(240, 65, 50)),
    ("residue", Color32::from_rgb(255, 165, 0)),
];

fn kind_colour(k: &str) -> Color32 {
    KIND.iter().find(|(n, _)| *n == k).map_or(Color32::GRAY, |(_, c)| *c)
}

impl App {
    fn new(root: PathBuf) -> App {
        let mut a = App { root, names: vec![], filter: String::new(), cur: None, run: String::new(), layout: "stage".into(),
            centre: [0.0, 0.0], zoom: 0.1, opacity: 1.0, show: [true, true, true, true, true, true], fit_next: true, status: String::new() };
        a.refresh();
        a
    }

    fn refresh(&mut self) {
        self.names = std::fs::read_dir(&self.root).map(|rd| rd.filter_map(|e| e.ok())
            .filter(|e| e.path().join("session.json").exists()).map(|e| e.file_name().to_string_lossy().to_string()).collect())
            .unwrap_or_default();
        self.names.sort();
        self.names.reverse();
        self.status = format!("{} sessions in {}", self.names.len(), self.root.display());
    }

    fn positions(&self) -> Vec<[f64; 2]> {
        let Some(s) = &self.cur else { return vec![] };
        if let Some(p) = s.poses.get(&self.layout) {
            if p.p.len() == s.frames.len() {
                return p.p.clone();
            }
        }
        s.frames.iter().map(|f| s.s2c(f.xy)).collect()
    }

    fn fit(&mut self, rect: Rect) {
        let pos = self.positions();
        let Some(s) = &self.cur else { return };
        if pos.is_empty() {
            return;
        }
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for (p, fr) in pos.iter().zip(&s.frames) {
            lo = [lo[0].min(p[0]), lo[1].min(p[1])];
            hi = [hi[0].max(p[0] + fr.size[0]), hi[1].max(p[1] + fr.size[1])];
        }
        self.centre = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        self.zoom = 0.95 * (rect.width() as f64 / (hi[0] - lo[0])).min(rect.height() as f64 / (hi[1] - lo[1]));
    }

    fn to_screen(&self, rect: Rect, c: [f64; 2]) -> Pos2 {
        Pos2::new(rect.center().x + ((c[0] - self.centre[0]) * self.zoom) as f32, rect.center().y + ((c[1] - self.centre[1]) * self.zoom) as f32)
    }

    fn to_canvas(&self, rect: Rect, p: Pos2) -> [f64; 2] {
        [self.centre[0] + (p.x - rect.center().x) as f64 / self.zoom, self.centre[1] + (p.y - rect.center().y) as f64 / self.zoom]
    }
}

fn load_tex(ctx: &egui::Context, path: &Path) -> Option<TextureHandle> {
    let img = image::open(path).ok()?;
    let img = if img.width().max(img.height()) > 1024 { img.thumbnail(1024, 1024) } else { img };
    let rgba = img.to_rgba8();
    let ci = egui::ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], rgba.as_raw());
    Some(ctx.load_texture(path.to_string_lossy(), ci, egui::TextureOptions::LINEAR))
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut open: Option<String> = None;
        egui::SidePanel::left("sessions").default_width(300.0).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("photos:");
                let mut r = self.root.to_string_lossy().to_string();
                if ui.text_edit_singleline(&mut r).lost_focus() {
                    self.root = PathBuf::from(r);
                    self.refresh();
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Refresh").clicked() {
                    self.refresh();
                }
                ui.label("filter");
                ui.text_edit_singleline(&mut self.filter);
            });
            ui.separator();
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                for n in &self.names {
                    if !self.filter.is_empty() && !n.contains(&self.filter) {
                        continue;
                    }
                    let sel = self.cur.as_ref().map_or(false, |s| s.dir.file_name().map_or(false, |d| d.to_string_lossy() == *n));
                    if ui.selectable_label(sel, n).clicked() {
                        open = Some(n.clone());
                    }
                }
            });
            ui.separator();
            if let Some(s) = &mut self.cur {
                ui.label(format!("{} frames, {}, {}", s.frames.len(), s.info["objective"].as_str().unwrap_or("?"), s.info["tag"].as_str().unwrap_or("")));
                if !s.runs.is_empty() {
                    let before = self.run.clone();
                    egui::ComboBox::from_label("run").selected_text(&self.run).show_ui(ui, |ui| {
                        for r in s.runs.clone() {
                            ui.selectable_value(&mut self.run, r.clone(), r);
                        }
                    });
                    if self.run != before {
                        s.load_run(&self.run);
                    }
                }
                ui.label("frames placed by:");
                let mut methods: Vec<String> = s.poses.keys().cloned().collect();
                methods.sort();
                ui.radio_value(&mut self.layout, "stage".to_string(), "stage (M · s)");
                for m in methods {
                    ui.radio_value(&mut self.layout, m.clone(), format!("stitch: {m}"));
                }
            }
            ui.separator();
            for (i, n) in ["images", "outlines", "numbers", "pairs", "objects", "overlap map"].iter().enumerate() {
                ui.checkbox(&mut self.show[i], *n);
            }
            ui.add(egui::Slider::new(&mut self.opacity, 0.1..=1.0).text("opacity"));
            if ui.button("Fit (Home)").clicked() {
                self.fit_next = true;
            }
            ui.separator();
            for (k, c) in KIND {
                ui.colored_label(c, k);
            }
        });
        if let Some(n) = open {
            self.cur = Session::open(&self.root.join(&n));
            self.run = self.cur.as_ref().and_then(|s| s.runs.last().cloned()).unwrap_or_default();
            self.layout = self.cur.as_ref().and_then(|s| {
                ["hybrid", "PC", "XFeat"].iter().find(|m| s.poses.contains_key(**m)).map(|m| m.to_string())
            }).unwrap_or("stage".into());
            self.fit_next = true;
        }
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.label(&self.status);
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
            let rect = resp.rect;
            painter.rect_filled(rect, 0.0, Color32::from_gray(24));
            if self.cur.is_none() {
                painter.text(rect.center(), Align2::CENTER_CENTER, "choose a session", FontId::proportional(18.0), Color32::GRAY);
                return;
            }
            if self.fit_next || ui.input(|i| i.key_pressed(egui::Key::Home)) || resp.double_clicked() {
                self.fit(rect);
                self.fit_next = false;
            }
            if resp.dragged() {
                let d = resp.drag_delta();
                self.centre[0] -= d.x as f64 / self.zoom;
                self.centre[1] -= d.y as f64 / self.zoom;
            }
            if let Some(hp) = resp.hover_pos() {
                let sc = ui.input(|i| i.smooth_scroll_delta.y);
                if sc != 0.0 {
                    let before = self.to_canvas(rect, hp);
                    self.zoom *= (1.0 + sc as f64 / 400.0).clamp(0.5, 2.0);
                    let after = self.to_canvas(rect, hp);
                    self.centre[0] += before[0] - after[0];
                    self.centre[1] += before[1] - after[1];
                }
            }
            let pos = self.positions();
            let hover = resp.hover_pos().map(|p| self.to_canvas(rect, p));
            let (show, opacity, zoom) = (self.show, self.opacity, self.zoom);
            let layout = self.layout.clone();
            let corners: Vec<(Pos2, Pos2)> = {
                let s = self.cur.as_ref().unwrap();
                s.frames.iter().zip(&pos).map(|(fr, p)| (self.to_screen(rect, *p), self.to_screen(rect, [p[0] + fr.size[0], p[1] + fr.size[1]]))).collect()
            };
            let overlap_shapes: Vec<Vec<Pos2>> = {
                let s = self.cur.as_ref().unwrap();
                let mut v = vec![];
                if show[5] {
                    if let Some(om) = &s.overlap {
                        if let Some(g) = om.get("rows").or_else(|| om.get("global")) {
                            let ext = xy(&g["ext"]);
                            let ys: Vec<f64> = g["ys"].as_array().map(|a| a.iter().map(f).collect()).unwrap_or_default();
                            if let Some(xs) = g["xs"].as_array() {
                                for (r, row) in xs.iter().enumerate() {
                                    for x in row.as_array().into_iter().flatten() {
                                        let (x0, y0) = (f(x), ys.get(r).copied().unwrap_or(0.0));
                                        v.push([[x0, y0], [x0 + ext[0], y0], [x0 + ext[0], y0 + ext[1]], [x0, y0 + ext[1]]]
                                            .iter().map(|c| self.to_screen(rect, s.s2c(*c))).collect());
                                    }
                                }
                            }
                        }
                    }
                }
                v
            };
            let s = self.cur.as_mut().unwrap();
            let mut hovered: Option<usize> = None;
            for (k, fr) in s.frames.iter_mut().enumerate() {
                let (a, b) = corners[k];
                let r = Rect::from_two_pos(a, b);
                if !r.intersects(rect) {
                    continue;
                }
                if show[0] {
                    if fr.tex.is_none() && !fr.tried {
                        fr.tried = true;
                        fr.tex = load_tex(ui.ctx(), &s.dir.join(&fr.name));
                    }
                    if let Some(t) = &fr.tex {
                        let a8 = (opacity * 255.0) as u8;
                        painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::from_rgba_unmultiplied(a8, a8, a8, a8));
                    }
                }
                if let Some(h) = hover {
                    let p = pos[k];
                    if h[0] >= p[0] && h[1] >= p[1] && h[0] <= p[0] + fr.size[0] && h[1] <= p[1] + fr.size[1] {
                        hovered = Some(k);
                    }
                }
            }
            for (k, fr) in s.frames.iter().enumerate() {
                let (a, b) = corners[k];
                let r = Rect::from_two_pos(a, b);
                if show[1] {
                    let c = if hovered == Some(k) { Color32::WHITE } else { Color32::from_rgba_unmultiplied(255, 205, 0, 160) };
                    painter.rect_stroke(r, 0.0, Stroke::new(if hovered == Some(k) { 2.0_f32 } else { 1.0_f32 }, c));
                }
                if show[2] {
                    painter.text(a + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, format!("{k}"), FontId::proportional(13.0), Color32::from_rgb(255, 205, 0));
                }
                if show[4] {
                    if let Some(ents) = s.ents.get(&fr.stem) {
                        let p = pos[k];
                        let sp = |q: [f64; 2]| Pos2::new(rect.center().x + ((p[0] + q[0] - self.centre[0]) * zoom) as f32, rect.center().y + ((p[1] + q[1] - self.centre[1]) * zoom) as f32);
                        for e in ents {
                            let col = kind_colour(&e.kind);
                            if e.poly.len() >= 3 {
                                painter.add(Shape::closed_line(e.poly.iter().map(|q| sp(*q)).collect(), Stroke::new(1.2_f32, col)));
                            } else {
                                painter.rect_stroke(Rect::from_two_pos(sp([e.bbox[0], e.bbox[1]]), sp([e.bbox[2], e.bbox[3]])), 0.0, Stroke::new(1.2_f32, col));
                            }
                            if e.kind == "cross" {
                                let c = sp(e.centroid);
                                painter.line_segment([c - Vec2::new(6.0, 0.0), c + Vec2::new(6.0, 0.0)], Stroke::new(1.5_f32, col));
                                painter.line_segment([c - Vec2::new(0.0, 6.0), c + Vec2::new(0.0, 6.0)], Stroke::new(1.5_f32, col));
                            }
                            let _ = e.id;
                        }
                    }
                }
            }
            if show[3] {
                if let Some(ps) = s.poses.get(&layout).or_else(|| s.poses.values().next()) {
                    for q in &ps.pairs {
                        if q.i >= pos.len() || q.j >= pos.len() {
                            continue;
                        }
                        let ca = [pos[q.i][0] + s.frames[q.i].size[0] / 2.0, pos[q.i][1] + s.frames[q.i].size[1] / 2.0];
                        let cb = [pos[q.j][0] + s.frames[q.j].size[0] / 2.0, pos[q.j][1] + s.frames[q.j].size[1] / 2.0];
                        let col = if q.ok { Color32::from_rgb(0, 220, 70) } else { Color32::from_rgb(240, 50, 50) };
                        let (a, b) = (self_to(rect, self.centre, zoom, ca), self_to(rect, self.centre, zoom, cb));
                        painter.line_segment([a, b], Stroke::new(2.0_f32, col));
                        painter.text(a.lerp(b, 0.5), Align2::CENTER_CENTER, format!("{:.2}", q.ncc), FontId::proportional(11.0), col);
                    }
                }
            }
            for poly in overlap_shapes {
                painter.add(Shape::closed_line(poly, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 60, 60, 170))));
            }
            if let (Some(om), true) = (&s.overlap, show[5]) {
                if let Some(objs) = om.get("rows").or_else(|| om.get("global")).and_then(|g| g["objects"].as_array()) {
                    for o in objs {
                        let k = o["kind"].as_str().unwrap_or("?");
                        let pts: Vec<Pos2> = [[f(&o["x0"]), f(&o["y0"])], [f(&o["x1"]), f(&o["y0"])], [f(&o["x1"]), f(&o["y1"])], [f(&o["x0"]), f(&o["y1"])]]
                            .iter().map(|c| self_to(rect, self.centre, zoom, s.s2c(*c))).collect();
                        painter.add(Shape::closed_line(pts, Stroke::new(1.5_f32, kind_colour(k))));
                    }
                }
            }
            self.status = match hovered {
                Some(k) => {
                    let fr = &s.frames[k];
                    format!("frame {k} {}  stage ({:.1}, {:.1}) µm  z {:.2}  grid {}  exposure {:.2} ms  |  pose ({:.2}, {:.2}) px  [{}]",
                        fr.stem, fr.xy[0], fr.xy[1], f(&fr.json["z_um"]), fr.json["grid"], (f(&fr.meta["t_exp_end"]) - f(&fr.meta["t_exp_start"])) / 1e6,
                        pos[k][0], pos[k][1], layout)
                }
                None => format!("{}  |  zoom {:.3}  |  {} frames, placed by {}", s.dir.display(), zoom, s.frames.len(), layout),
            };
        });
    }
}

fn self_to(rect: Rect, centre: [f64; 2], zoom: f64, c: [f64; 2]) -> Pos2 {
    Pos2::new(rect.center().x + ((c[0] - centre[0]) * zoom) as f32, rect.center().y + ((c[1] - centre[1]) * zoom) as f32)
}
