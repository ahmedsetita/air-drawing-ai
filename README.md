# 🎨 Virtual Air Drawing

A professional-grade AI computer vision application that lets you draw in the air using hand gestures. Powered by **MediaPipe** and **OpenCV** with advanced Kalman filtering for smooth, precise control.

![Demo](https://via.placeholder.com/800x400?text=Virtual+Air+Drawing+Demo)

## ✨ Features

-   **Precision Tracking**: Uses Kalman filters to smooth out hand jitter for professional-looking lines.
-   **Smart 3-Mode System**: Dedicated modes for Locking (Safety), Drawing, and Clicking to prevent accidents.
-   **Advanced Tools**:
    -   **Brushes**: Normal, Neon, Glow, Spray, Translucent.
    -   **Shapes**: Intelligent Line, Rectangle, and Ellipse tools.
    -   **Bucket Fill**: Flood fill closed areas with color.
-   **Gesture Control**: Intuitive hand gestures for all interactions.
-   **Save Artwork**: Export your creations to high-quality images.

---

## 🎮 Controls

The application uses a **3-Mode Interaction System** to ensure you only draw or click when you intend to.

### 🔄 Mode Switching
**GESTURE:** Make a **FIST** with your **LEFT HAND** to cycle through modes.
*(Wait 1.5 seconds between switches)*

### 1. 🔒 LOCKED MODE (Red Indicator)
*Safety Mode. The application starts here.*
-   **Status:** System is locked. Cursor moves, but touches/clicks are disabled.
-   **Use:** Rest your hands, talk, or look at the screen without drawing.

### 2. ✏️ DRAW MODE (Green Indicator)
*Creative Mode. Used for drawing on the canvas.*
-   **DRAW:** Use **RIGHT HAND (1 Finger / Point)** to draw.
-   **CHANGE COLOR:** Use **RIGHT HAND (3 Fingers)** to cycle colors.

### 3. 🖱️ CLICK MODE (Yellow Indicator)
*Interaction Mode. Used for selecting tools from the toolbar.*
-   **MOVE CURSOR:** Use **RIGHT HAND** to hover over buttons.
-   **CLICK:** **PINCH** with **EITHER HAND** (Thumb + Index touching) to click the button.

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| **S** | **Save** active canvas to file |
| **U** | **Undo** last stroke |
| **R** | **Redo** last undo |
| **C** | **Clear** the entire canvas |
| **Q** | **Quit** application |

---

## 🚀 Installation & Setup

1.  **Install Python 3.8+**
2.  **Install Dependencies**:
    ```bash
    pip install opencv-python mediapipe numpy pillow
    ```
3.  **Run the App**:
    ```bash
    python virtual_air_drawing.py
    ```

## �️ Technology Stack

-   **OpenCV**: Image processing and drawing.
-   **MediaPipe**: Real-time high-fidelity hand tracking.
-   **NumPy**: Vector scaling and math operations.
-   **Kalman Filter**: Custom implementation for noise reduction and motion smoothing.
