"""
Autonomous Military Robot - Real-Time Streamlit App
Run with: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import time
import math
import heapq
from PIL import Image
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Set
from enum import Enum

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Autonomous Military Robot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0a0e1a; color: #c8d8e8; }
    .block-container { padding-top: 1rem; }
    .metric-box {
        background: #0f1628;
        border: 1px solid #1e3a5f;
        border-radius: 6px;
        padding: 8px 12px;
        margin: 3px 0;
        font-family: 'Courier New', monospace;
        font-size: 13px;
    }
    .alert-red    { color: #ff4444; font-weight: bold; font-size: 18px; }
    .alert-yellow { color: #ffd700; font-weight: bold; font-size: 18px; }
    .alert-green  { color: #00ff88; font-weight: bold; font-size: 18px; }
    .alert-blue   { color: #00d4ff; font-weight: bold; font-size: 18px; }
    h1, h2, h3 { color: #00d4ff !important; font-family: 'Courier New', monospace; }
    .stButton > button {
        background: #0f1628;
        color: #00d4ff;
        border: 1px solid #1e3a5f;
        border-radius: 4px;
        font-family: 'Courier New', monospace;
    }
    .stButton > button:hover { border-color: #00d4ff; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ENUMS & DATA CLASSES
# ─────────────────────────────────────────────

class ThreatClass(Enum):
    WEAPON             = "WEAPON"
    SUSPICIOUS_PACKAGE = "SUSPICIOUS_PACKAGE"
    PERSON             = "PERSON"
    VEHICLE            = "VEHICLE"
    DEVICE             = "DEVICE"
    OBJECT             = "OBJECT"

class MissionMode(Enum):
    SURVEILLANCE  = "SURVEILLANCE"
    THREAT_ALERT  = "THREAT_ALERT"
    WEAPON_ALERT  = "WEAPON_ALERT"
    PACKAGE_ALERT = "PACKAGE_ALERT"
    EVACUATION    = "EVACUATION"
    ALL_CLEAR     = "ALL_CLEAR"

class ActionType(Enum):
    SCAN       = "SCAN"
    TRACK      = "TRACK"
    ALERT      = "ALERT"
    NEUTRALIZE = "NEUTRALIZE"
    EVACUATE   = "EVACUATE"
    ALL_CLEAR  = "ALL_CLEAR"

THREAT_LEVELS = {
    ThreatClass.WEAPON:             0.95,
    ThreatClass.SUSPICIOUS_PACKAGE: 0.80,
    ThreatClass.PERSON:             0.60,
    ThreatClass.VEHICLE:            0.50,
    ThreatClass.DEVICE:             0.40,
    ThreatClass.OBJECT:             0.10,
}

COCO_TO_THREAT = {
    "person": ThreatClass.PERSON,
    "bicycle": ThreatClass.VEHICLE, "car": ThreatClass.VEHICLE,
    "motorcycle": ThreatClass.VEHICLE, "bus": ThreatClass.VEHICLE,
    "truck": ThreatClass.VEHICLE,
    "backpack": ThreatClass.SUSPICIOUS_PACKAGE,
    "handbag": ThreatClass.SUSPICIOUS_PACKAGE,
    "suitcase": ThreatClass.SUSPICIOUS_PACKAGE,
    "knife": ThreatClass.WEAPON, "scissors": ThreatClass.WEAPON,
    "cell phone": ThreatClass.DEVICE, "laptop": ThreatClass.DEVICE,
    "remote": ThreatClass.DEVICE,
}

THREAT_COLORS_BGR = {
    ThreatClass.WEAPON:             (0,   0,   255),
    ThreatClass.SUSPICIOUS_PACKAGE: (0,  100,  255),
    ThreatClass.PERSON:             (0,  165,  255),
    ThreatClass.VEHICLE:            (0,  255,  255),
    ThreatClass.DEVICE:             (200, 200,   0),
    ThreatClass.OBJECT:             (180, 180,  180),
}

MODE_INFO = {
    MissionMode.SURVEILLANCE:  ("SURVEILLANCE",  "#00d4ff", "Scanning area..."),
    MissionMode.ALL_CLEAR:     ("ALL CLEAR",      "#00ff88", "Area is safe"),
    MissionMode.THREAT_ALERT:  ("THREAT ALERT",   "#ffd700", "Threat detected!"),
    MissionMode.WEAPON_ALERT:  ("!! WEAPON !!",   "#ff4444", "WEAPON DETECTED - NEUTRALIZE"),
    MissionMode.PACKAGE_ALERT: ("PACKAGE ALERT",  "#ff8c00", "Suspicious package found"),
    MissionMode.EVACUATION:    ("EVACUATION",     "#44aaff", "Evacuating civilians"),
}

@dataclass
class Detection:
    threat_class: ThreatClass
    label: str
    confidence: float
    threat_level: float
    bbox: Tuple[int,int,int,int]
    center: Tuple[int,int]

@dataclass
class Decision:
    action: ActionType
    mode: MissionMode
    description: str
    threat_score: float
    target: Optional[Detection] = None


# ─────────────────────────────────────────────
# OBJECT DETECTOR
# ─────────────────────────────────────────────

@st.cache_resource
def load_yolo():
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        return model, True
    except Exception as e:
        return None, False

def detect_objects(frame: np.ndarray, model, conf_thresh=0.40) -> List[Detection]:
    if model is None:
        return []
    h, w = frame.shape[:2]
    results = model(frame, conf=conf_thresh, verbose=False)[0]
    detections = []
    if results.boxes is None:
        return detections
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label  = results.names[cls_id].lower()
        conf   = float(box.conf[0])
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        tc = COCO_TO_THREAT.get(label, ThreatClass.OBJECT)
        tl = THREAT_LEVELS[tc]
        cx, cy = (x1+x2)//2, (y1+y2)//2
        detections.append(Detection(tc, label, round(conf,2), tl,
                                    (x1,y1,x2,y2), (cx,cy)))
    return detections


# ─────────────────────────────────────────────
# A* PATH PLANNER
# ─────────────────────────────────────────────

def astar(grid_cols, grid_rows, start, goal, obstacles):
    DIRS = [(0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]
    def h(a,b):
        dx,dy=abs(a[0]-b[0]),abs(a[1]-b[1])
        return max(dx,dy)+(math.sqrt(2)-1)*min(dx,dy)
    def valid(p):
        return 0<=p[0]<grid_cols and 0<=p[1]<grid_rows

    if goal in obstacles:
        # find nearest free
        for r in range(1,5):
            for dx in range(-r,r+1):
                for dy in range(-r,r+1):
                    c=(goal[0]+dx,goal[1]+dy)
                    if valid(c) and c not in obstacles:
                        goal=c; break
                else: continue; break
            else: continue; break

    open_heap=[(h(start,goal), start)]
    gscore={start:0.0}
    parent={start:None}
    closed=set()

    while open_heap:
        _,cur = heapq.heappop(open_heap)
        if cur==goal:
            path=[]
            while cur: path.append(cur); cur=parent[cur]
            return list(reversed(path))
        closed.add(cur)
        for dx,dy in DIRS:
            nb=(cur[0]+dx,cur[1]+dy)
            if not valid(nb) or nb in obstacles or nb in closed: continue
            g=gscore[cur]+math.hypot(dx,dy)
            if g<gscore.get(nb,1e9):
                gscore[nb]=g; parent[nb]=cur
                heapq.heappush(open_heap,(g+h(nb,goal),nb))
    return []

def update_planner(detections, frame_w, frame_h, cols=32, rows=24):
    obstacles=set()
    threat_map={}
    for d in detections:
        x1,y1,x2,y2 = d.bbox
        gc_x1=int(x1/frame_w*cols); gc_y1=int(y1/frame_h*rows)
        gc_x2=int(x2/frame_w*cols); gc_y2=int(y2/frame_h*rows)
        for gx in range(max(0,gc_x1),min(cols,gc_x2+1)):
            for gy in range(max(0,gc_y1),min(rows,gc_y2+1)):
                if d.threat_class in (ThreatClass.WEAPON,ThreatClass.SUSPICIOUS_PACKAGE):
                    obstacles.add((gx,gy))
                else:
                    threat_map[(gx,gy)]=max(threat_map.get((gx,gy),0),d.threat_level)
    return obstacles, threat_map

def grid_to_pixel(gx,gy,fw,fh,cols=32,rows=24):
    return int((gx+0.5)/cols*fw), int((gy+0.5)/rows*fh)

def pixel_to_grid(px,py,fw,fh,cols=32,rows=24):
    gx=max(0,min(cols-1,int(px/fw*cols)))
    gy=max(0,min(rows-1,int(py/fh*rows)))
    return gx,gy


# ─────────────────────────────────────────────
# DECISION ENGINE
# ─────────────────────────────────────────────

def decide(detections: List[Detection]) -> Decision:
    if not detections:
        return Decision(ActionType.SCAN, MissionMode.SURVEILLANCE,
                        "No objects detected - scanning area", 0.0)

    by_threat = sorted(detections, key=lambda d: d.threat_level*d.confidence, reverse=True)
    top = by_threat[0]
    max_threat = top.threat_level * top.confidence

    weapons  = [d for d in detections if d.threat_class==ThreatClass.WEAPON]
    packages = [d for d in detections if d.threat_class==ThreatClass.SUSPICIOUS_PACKAGE]
    persons  = [d for d in detections if d.threat_class==ThreatClass.PERSON]
    vehicles = [d for d in detections if d.threat_class==ThreatClass.VEHICLE]

    if weapons:
        w=weapons[0]
        return Decision(ActionType.NEUTRALIZE, MissionMode.WEAPON_ALERT,
                        f"WEAPON '{w.label}' detected! conf={w.confidence:.0%} at ({w.center[0]},{w.center[1]})",
                        w.threat_level*w.confidence, target=w)
    if packages:
        p=packages[0]
        return Decision(ActionType.ALERT, MissionMode.PACKAGE_ALERT,
                        f"Suspicious package '{p.label}' conf={p.confidence:.0%}",
                        p.threat_level*p.confidence, target=p)
    if len(persons)>=3:
        return Decision(ActionType.EVACUATE, MissionMode.EVACUATION,
                        f"Crowd: {len(persons)} persons detected - evacuation protocol",
                        0.75)
    if max_threat>=0.65:
        return Decision(ActionType.ALERT, MissionMode.THREAT_ALERT,
                        f"High threat: {top.threat_class.value} conf={top.confidence:.0%}",
                        max_threat, target=top)
    if persons:
        return Decision(ActionType.TRACK, MissionMode.SURVEILLANCE,
                        f"Tracking {len(persons)} person(s)",
                        0.4, target=persons[0])
    if vehicles:
        return Decision(ActionType.TRACK, MissionMode.SURVEILLANCE,
                        f"Vehicle detected: {vehicles[0].label}",
                        0.3, target=vehicles[0])
    return Decision(ActionType.ALL_CLEAR, MissionMode.ALL_CLEAR,
                    f"Low-threat objects ({len(detections)}). Area clear.",
                    max_threat)


# ─────────────────────────────────────────────
# FRAME ANNOTATION
# ─────────────────────────────────────────────

def annotate_frame(frame, detections, path_pixels, robot_px, decision,
                   show_path, show_grid, cols=32, rows=24):
    out = frame.copy()
    fh, fw = out.shape[:2]

    # Grid overlay
    if show_grid:
        for c in range(cols):
            cv2.line(out,(c*fw//cols,0),(c*fw//cols,fh),(20,40,20),1)
        for r in range(rows):
            cv2.line(out,(0,r*fh//rows),(fw,r*fh//rows),(20,40,20),1)

    # Bounding boxes
    for d in detections:
        x1,y1,x2,y2 = d.bbox
        color = THREAT_COLORS_BGR[d.threat_class]
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
        # Threat bar
        bw=x2-x1
        cv2.rectangle(out,(x1,y1-8),(x1+bw,y1-2),(40,40,40),-1)
        cv2.rectangle(out,(x1,y1-8),(x1+int(bw*d.threat_level),y1-2),color,-1)
        # Label
        tag=f"{d.threat_class.value} {d.confidence:.0%}"
        (tw,th),_=cv2.getTextSize(tag,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
        cv2.rectangle(out,(x1,y1-24),(x1+tw+4,y1-8),color,-1)
        cv2.putText(out,tag,(x1+2,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),1)
        cv2.circle(out,d.center,4,color,-1)

    # Path
    if show_path and len(path_pixels)>1:
        for i in range(1,len(path_pixels)):
            cv2.line(out,path_pixels[i-1],path_pixels[i],(0,220,100),2)
        cv2.circle(out,path_pixels[-1],8,(0,255,128),-1)
        cv2.putText(out,"TARGET",(path_pixels[-1][0]+10,path_pixels[-1][1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,255,128),1)

    # Robot dot
    if robot_px:
        cv2.circle(out,robot_px,10,(0,255,255),-1)
        cv2.circle(out,robot_px,12,(255,255,255),2)
        cv2.putText(out,"ROBOT",(robot_px[0]+14,robot_px[1]+4),
                    cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,255,255),1)

    # Bottom banner
    if decision:
        mode_str,mode_col,_ = MODE_INFO[decision.mode]
        r=int(mode_col[1:3],16); g=int(mode_col[3:5],16); b=int(mode_col[5:7],16)
        cv2.rectangle(out,(0,fh-34),(fw,fh),(8,16,26),-1)
        cv2.putText(out,
            f"MODE: {mode_str}  |  {decision.action.value}  |  THREAT: {decision.threat_score:.0%}",
            (8,fh-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(b,g,r),1)

    return out


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

def init_state():
    defaults = dict(
        running=False,
        log=[],
        stats=dict(frames=0, alerts=0, weapons=0, persons=0, decisions=0),
        last_decision=None,
        show_path=True,
        show_grid=False,
        conf_thresh=0.40,
        camera_idx=0,
    )
    for k,v in defaults.items():
        if k not in st.session_state:
            st.session_state[k]=v

init_state()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙ Controls")

    col1,col2=st.columns(2)
    with col1:
        if st.button("▶ START" if not st.session_state.running else "⏸ PAUSE",
                     use_container_width=True):
            st.session_state.running = not st.session_state.running

    with col2:
        if st.button("↺ RESET", use_container_width=True):
            st.session_state.stats = dict(frames=0,alerts=0,weapons=0,persons=0,decisions=0)
            st.session_state.log   = []

    st.markdown("---")
    st.markdown("### Camera")
    st.session_state.camera_idx = st.selectbox(
        "Camera Index", [0,1,2], index=0,
        help="0=built-in, 1=USB cam, etc.")

    st.markdown("### Detection")
    st.session_state.conf_thresh = st.slider(
        "Confidence Threshold", 0.20, 0.90, 0.40, 0.05)

    st.markdown("### Overlay")
    st.session_state.show_path = st.checkbox("Show A* Path", value=True)
    st.session_state.show_grid = st.checkbox("Show Planning Grid", value=False)

    st.markdown("---")
    st.markdown("### Threat Legend")
    legend = [
        ("#ff4444","WEAPON (0.95)"),
        ("#ff6400","SUSPICIOUS PKG (0.80)"),
        ("#ffa500","PERSON (0.60)"),
        ("#ffff00","VEHICLE (0.50)"),
        ("#00c8ff","DEVICE (0.40)"),
        ("#b4b4b4","OBJECT (0.10)"),
    ]
    for col,name in legend:
        st.markdown(f'<span style="color:{col}">■</span> {name}',
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Model")
    st.info("YOLOv8n (COCO 80 classes)\nDownloads ~6MB on first run")


# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────

st.markdown("# 🤖 AUTONOMOUS MILITARY ROBOT — REAL-TIME SYSTEM")

# Status bar
status_cols = st.columns(5)
stats = st.session_state.stats

model, model_ok = load_yolo()

with status_cols[0]:
    st.metric("Model", "YOLOv8 OK" if model_ok else "MISSING", delta=None)
with status_cols[1]:
    st.metric("Frames", stats["frames"])
with status_cols[2]:
    st.metric("Alerts", stats["alerts"])
with status_cols[3]:
    st.metric("Weapons Found", stats["weapons"])
with status_cols[4]:
    st.metric("Persons Tracked", stats["persons"])

if not model_ok:
    st.error("""
**YOLOv8 not installed!** Open your terminal and run:
```
pip install ultralytics
```
Then refresh this page.
    """)

# ── Main columns ─────────────────────────────────────────────────────────────
left_col, right_col = st.columns([3, 1])

with left_col:
    cam_placeholder   = st.empty()
    status_placeholder = st.empty()

with right_col:
    st.markdown("### Mission Status")
    mode_placeholder   = st.empty()
    action_placeholder = st.empty()
    desc_placeholder   = st.empty()
    st.markdown("### Threat Level")
    threat_placeholder = st.empty()
    st.markdown("### Detected Objects")
    det_placeholder    = st.empty()
    st.markdown("### Decision Log")
    log_placeholder    = st.empty()


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

if not model_ok:
    cam_placeholder.warning("Waiting for YOLOv8... Run `pip install ultralytics` then refresh.")
    st.stop()

if not st.session_state.running:
    cam_placeholder.info("Click **▶ START** in the sidebar to begin real-time detection.")
    st.stop()

# Open camera
cap = cv2.VideoCapture(st.session_state.camera_idx)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    st.error(f"Cannot open camera {st.session_state.camera_idx}. "
             "Check it is connected and not used by another app.")
    st.stop()

COLS, ROWS = 32, 24
robot_grid = (COLS//2, ROWS-2)   # robot starts bottom-centre

FRAME_LIMIT = 500    # auto-stop after this many frames (prevent infinite loop)
frame_count = 0

try:
    while st.session_state.running and frame_count < FRAME_LIMIT:
        ret, frame = cap.read()
        if not ret:
            status_placeholder.error("Camera read failed!")
            break

        fw, fh = frame.shape[1], frame.shape[0]

        # ── Detection ─────────────────────────────────────────────────
        detections = detect_objects(frame, model, st.session_state.conf_thresh)

        # ── Path planning ─────────────────────────────────────────────
        obstacles, threat_map = update_planner(detections, fw, fh, COLS, ROWS)

        decision = decide(detections)

        path_pixels = []
        if decision.target:
            goal = pixel_to_grid(decision.target.center[0],
                                 decision.target.center[1], fw, fh, COLS, ROWS)
            path = astar(COLS, ROWS, robot_grid, goal, obstacles)
            path_pixels = [grid_to_pixel(gx,gy,fw,fh,COLS,ROWS) for gx,gy in path]

        robot_px = grid_to_pixel(*robot_grid, fw, fh, COLS, ROWS)

        # ── Annotate frame ────────────────────────────────────────────
        annotated = annotate_frame(
            frame, detections, path_pixels, robot_px, decision,
            st.session_state.show_path, st.session_state.show_grid, COLS, ROWS
        )

        # ── Update session stats ──────────────────────────────────────
        frame_count += 1
        st.session_state.stats["frames"]   += 1
        st.session_state.stats["decisions"] += 1
        if decision.mode in (MissionMode.THREAT_ALERT, MissionMode.WEAPON_ALERT,
                             MissionMode.PACKAGE_ALERT):
            st.session_state.stats["alerts"] += 1
        if any(d.threat_class==ThreatClass.WEAPON for d in detections):
            st.session_state.stats["weapons"] += 1
        if any(d.threat_class==ThreatClass.PERSON for d in detections):
            st.session_state.stats["persons"] += 1

        # Log
        ts = time.strftime("%H:%M:%S")
        log_entry = f"[{ts}] {decision.action.value} | {decision.description}"
        if (not st.session_state.log or
                st.session_state.log[-1] != log_entry):
            st.session_state.log.append(log_entry)
            if len(st.session_state.log) > 50:
                st.session_state.log = st.session_state.log[-50:]

        # ── Render frame ──────────────────────────────────────────────
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        cam_placeholder.image(rgb, channels="RGB",
                               caption=f"Frame {frame_count} | "
                                       f"{len(detections)} objects",
                               use_container_width=True)

        # ── Right panel ───────────────────────────────────────────────
        mode_str, mode_col, mode_hint = MODE_INFO[decision.mode]
        mode_placeholder.markdown(
            f'<p class="alert-{"red" if "WEAPON" in mode_str else "yellow" if "ALERT" in mode_str else "green" if "CLEAR" in mode_str else "blue"}">'
            f'{mode_str}</p>', unsafe_allow_html=True)
        action_placeholder.markdown(
            f"**Action:** `{decision.action.value}`")
        desc_placeholder.caption(decision.description)

        # Threat bar (HTML progress bar)
        t = decision.threat_score
        t_color = "#ff4444" if t>0.7 else ("#ffd700" if t>0.4 else "#00ff88")
        threat_placeholder.markdown(
            f'<div style="background:#111;border-radius:4px;height:20px;width:100%">'
            f'<div style="background:{t_color};height:20px;width:{t*100:.0f}%;'
            f'border-radius:4px;text-align:center;color:white;font-size:12px;'
            f'line-height:20px">{t:.0%}</div></div>',
            unsafe_allow_html=True)

        # Detections table
        if detections:
            rows_data = "\n".join(
                f"| {d.threat_class.value} | {d.label} | {d.confidence:.0%} | {d.threat_level:.2f} |"
                for d in detections[:10]
            )
            det_placeholder.markdown(
                "| Class | Label | Conf | Threat |\n|---|---|---|---|\n" + rows_data)
        else:
            det_placeholder.info("No objects detected")

        # Log
        log_text = "\n".join(reversed(st.session_state.log[-10:]))
        log_placeholder.code(log_text, language=None)

        status_placeholder.caption(
            f"Running | Camera {st.session_state.camera_idx} | "
            f"Conf >= {st.session_state.conf_thresh:.0%}")

        time.sleep(0.05)   # ~20 fps max

finally:
    cap.release()
    if frame_count >= FRAME_LIMIT:
        st.session_state.running = False
        st.info("Reached frame limit. Click START to continue.")
    st.rerun()
