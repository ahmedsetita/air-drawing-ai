# 🚀 Virtual Air Drawing - Quick Start

## Installation & Setup

### Step 1: Install Dependencies
```bash
pip install opencv-python mediapipe numpy pillow
```

### Step 2: Run the Application
```bash
python virtual_air_drawing.py
```

### Step 3: Start Drawing!
- Point your **index finger** up to draw
- Use **two fingers** to erase
- Make a **fist** to clear canvas
- **Swipe** with open hand to change colors
- Press **'s'** to save, **'q'** to quit

## ✋ Gesture Quick Reference

| Gesture | Action | How To |
|---------|--------|--------|
| ☝️ One finger | Draw | Point index finger up |
| ✌️ Two fingers | Erase | Index + middle up |
| ✊ Closed fist | Clear | Close all fingers |
| 🖐️ Open hand swipe | Change color | All fingers up, swipe left/right |
| ⌨️ Press 's' | Save | Keyboard |
| ⌨️ Press 'q' | Quit | Keyboard |

## 💡 Best Practices

1. **Good lighting** - Make sure your hand is well-lit
2. **Plain background** - Avoid cluttered backgrounds
3. **Distance** - Keep hand 1-2 feet from camera
4. **Smooth movements** - Draw slowly for better lines
5. **One hand** - Use only one hand at a time

## 🎨 Color Palette

Swipe through these colors:
- 🟢 Green (default)
- 🔵 Blue
- 🔴 Red
- 🔵 Cyan
- 🟣 Magenta
- 🟡 Yellow
- ⚪ White

## 🐛 Troubleshooting

**Camera not detected?**
- Check if another app is using the camera
- Try `ls /dev/video*` to see available cameras
- May need to change camera index in code: `cv2.VideoCapture(0)` → `cv2.VideoCapture(1)`

**Hand not detected?**
- Improve lighting
- Move closer to camera
- Use plain background

**Gestures not responding?**
- Make gestures clearer
- Hold gestures briefly
- Only use one hand

## 📁 Project Files

- `virtual_air_drawing.py` - Main application
- `README.md` - Full documentation
- `demo_visualization.py` - Demo image generator
- `air_drawing_demo.png` - Gesture controls guide
- `air_drawing_guide.png` - Usage instructions
- `QUICK_START.md` - This file

## 🎯 Example Session

```bash
# 1. Install dependencies
pip install opencv-python mediapipe numpy pillow

# 2. Run the app
python virtual_air_drawing.py

# 3. Draw something cool!
# - Point index finger to draw
# - Swipe to change colors
# - Press 's' to save

# 4. Check your saved drawings in current directory
# Files named: air_drawing_YYYYMMDD_HHMMSS.png
```

## 🌟 Use Cases

- **Teaching** - Visual explanations and demonstrations
- **Presentations** - Interactive whiteboarding
- **Art** - Digital sketching and doodling
- **Fun** - Entertainment and creative play
- **Accessibility** - Touch-free drawing interface

## 📚 Learn More

Check out the full `README.md` for:
- Detailed technical explanations
- Code structure breakdown
- Customization options
- Advanced features
- Future enhancement ideas

---

**Ready to draw in the air? Let's go! ✨**

## 🎥 What Happens When You Run

```
============================================================
Virtual Air Drawing - Starting!
============================================================

Controls:
  - Index finger up: Draw
  - Two fingers up: Erase
  - Closed fist: Clear canvas
  - Swipe left/right: Change color
  - Press 's': Save drawing
  - Press 'q': Quit

Starting camera...
```

The application window will open showing:
- Live camera feed
- Color palette at top
- Your hand skeleton overlay
- Drawing canvas
- Instructions on the right
- Current gesture at bottom

Have fun creating air art! 🎨✨
