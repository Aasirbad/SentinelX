# Autonomous Military Robot - Real-Time Streamlit App

Real-time object detection + A* path planning + decision making
in your browser using your webcam.

## Setup (Windows)

### Step 1 - Install
Double-click `install.bat`

OR in terminal:
```
pip install streamlit opencv-python ultralytics numpy Pillow
```

### Step 2 - Run
Double-click `run.bat`

OR in terminal:
```
streamlit run app.py
```

Then open: http://localhost:8501

## How to Use

1. Open http://localhost:8501 in your browser
2. Click **START** in the left sidebar
3. Allow camera access when prompted
4. Watch real-time detection, path planning, and decisions

## Controls (Sidebar)

| Control | Description |
|---|---|
| START / PAUSE | Toggle real-time processing |
| RESET | Clear stats and log |
| Camera Index | 0=built-in, 1=USB cam |
| Confidence | Detection sensitivity (0.2-0.9) |
| Show A* Path | Green path overlay |
| Show Grid | Planning grid overlay |

## Threat Levels

| Object | Threat |
|---|---|
| knife, scissors | 0.95 CRITICAL |
| backpack, handbag, suitcase | 0.80 HIGH |
| person | 0.60 MEDIUM |
| car, truck, bus | 0.50 MEDIUM |
| laptop, phone | 0.40 LOW |

## Troubleshooting

- **YOLOv8 not found**: Run `pip install ultralytics` then refresh
- **Camera not opening**: Try Camera Index 1 or 2 in sidebar
- **Black screen**: Allow camera in browser permissions
- **Slow**: Normal on CPU, ~5-10 FPS expected
