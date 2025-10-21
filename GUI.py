import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np
import os

# Configuration
# Use directory where this script is located to find model/scaler files
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "HGBR_model.joblib"
SCALER_NAME = "minmax_scaler.joblib"
MODEL_PATH = os.path.join(SCRIPT_DIR, MODEL_NAME)
SCALER_PATH = os.path.join(SCRIPT_DIR, SCALER_NAME)

# Define the exact order of features expected by the model/scaler
FEATURE_NAMES = [
    "PC1-C1", "PC1-C2", "PC1-C3", "PC1-C4", "PC1-C5", "PC1-C6", "PC1-C7",
    "PC2-C1", "PC2-C2", "PC2-C3", "PC2-C4", "PC2-C5", "PC2-C6", "PC2-C7",
    "Pressure (MPa)", "Temperature (K)", "Time (min)", "Flow (ml/min)",
    "Dp (mm)", "Cosolvent (µl)"
]

# Global Variables
model = None
scaler = None
input_entries = {}  # Dictionary to store entry widgets

# --- GUI Styling ---
BG_COLOR = "#F0F0F0"        # Light grey background
INPUT_BG_COLOR = "#FFFFFF"  # White input background
BUTTON_COLOR = "#9ACD32"    # Green button
BUTTON_TEXT_COLOR = "#FFFFFF"
LABEL_COLOR = "#333333"     # Dark grey text
OUTPUT_COLOR = "#000080"    # Navy blue for output
FONT_FAMILY = "Segoe UI"    # Modern font
FONT_SIZE_NORMAL = 10
FONT_SIZE_LARGE = 12
FONT_SIZE_XLARGE = 14

# Functions

def load_model_and_scaler():
    """Loads the HGBR_model and minmax_scaler from relative paths."""
    global model, scaler
    try:
        # Debug: Show paths being used
        print(f"Looking for model at: {MODEL_PATH}")
        print(f"Looking for scaler at: {SCALER_PATH}")

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_NAME}")
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(f"Scaler file not found: {SCALER_NAME}")

        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model and Scaler loaded successfully.")
        return True

    except FileNotFoundError as e:
        messagebox.showerror("File Not Found", str(e))
        return False
    except Exception as e:
        messagebox.showerror("Loading Error", f"Unexpected error loading model/scaler:\n{e}")
        return False


def predict_yield():
    """Gathers inputs, scales them, predicts yield, and updates GUI."""
    global model, scaler, input_entries, output_yield_label

    if model is None or scaler is None:
        messagebox.showwarning("Not Ready", "Model or scaler failed to load. Please restart.")
        return

    input_values = []
    try:
        # Gather user inputs in correct feature order
        for feature in FEATURE_NAMES:
            entry_widget = input_entries[feature]
            value_str = entry_widget.get().strip()
            if value_str == "":
                messagebox.showerror("Input Missing", f"Please enter a value for '{feature}'.")
                entry_widget.focus()
                return
            input_values.append(float(value_str))

        # Convert to 2D numpy array (1 sample, n_features)
        input_array = np.array(input_values).reshape(1, -1)

        # Scale the input
        scaled_input = scaler.transform(input_array)

        # Predict yield
        prediction = model.predict(scaled_input)
        predicted_yield = prediction[0]

        # Display result formatted to 3 decimal places
        output_yield_label.config(text=f"{predicted_yield:.3f} wt %")

    except ValueError as e:
        messagebox.showerror("Invalid Input", f"Please enter valid numbers.\nError: {e}")
    except Exception as e:
        messagebox.showerror("Prediction Failed", f"Error during prediction:\n{e}")
        output_yield_label.config(text="-")


# --- GUI Setup ---

def create_gui():
    """Creates and runs the main Tkinter GUI."""
    global input_entries, output_yield_label

    root = tk.Tk()
    root.title("Essential Oil Yield Predictor (HGBR model)")
    root.configure(bg=BG_COLOR)
    root.geometry("850x500")  # Slightly taller for better scrolling

    # Style Configuration
    style = ttk.Style(root)
    try:
        style.theme_use('clam')
    except tk.TclError:
        print("Theme 'clam' not available. Using default.")

    style.configure("TLabel", background=BG_COLOR, foreground=LABEL_COLOR,
                    font=(FONT_FAMILY, FONT_SIZE_NORMAL))
    style.configure("Title.TLabel", font=(FONT_FAMILY, FONT_SIZE_XLARGE, "bold"))
    style.configure("Output.TLabel", font=(FONT_FAMILY, FONT_SIZE_XLARGE, "bold"),
                    foreground=OUTPUT_COLOR)
    style.configure("TButton", font=(FONT_FAMILY, FONT_SIZE_LARGE),
                    background=BUTTON_COLOR, foreground=BUTTON_TEXT_COLOR)
    style.map("TButton",
              background=[('active', '#45a049')],
              foreground=[('active', BUTTON_TEXT_COLOR)])
    style.configure("TEntry", fieldbackground=INPUT_BG_COLOR,
                    font=(FONT_FAMILY, FONT_SIZE_NORMAL))
    style.configure("TFrame", background=BG_COLOR)

    # Main Content Frame
    content_frame = ttk.Frame(root, padding="15")
    content_frame.pack(expand=True, fill=tk.BOTH)

    # Title
    title_label = ttk.Label(content_frame, text="Essential Oil Yield Prediction", style="Title.TLabel")
    title_label.pack(pady=(0, 20))

    # Scrollable Input Area
    canvas = tk.Canvas(content_frame, bg=BG_COLOR, highlightthickness=0)
    scrollbar = ttk.Scrollbar(content_frame, orient=tk.VERTICAL, command=canvas.yview)
    scrollable_frame = ttk.Frame(canvas)

    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    canvas_frame = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

    def on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))

    scrollable_frame.bind("<Configure>", on_frame_configure)

    # Input Fields
    num_features = len(FEATURE_NAMES)
    cols = 2  # Two columns of label + entry
    feature_index = 0

    for r in range((num_features + cols - 1) // cols):
        for c in range(cols):
            if feature_index >= num_features:
                break
            feature = FEATURE_NAMES[feature_index]

            # Label
            label = ttk.Label(scrollable_frame, text=f"{feature}:")
            label.grid(row=r, column=c*2, padx=(5, 2), pady=5, sticky="w")

            # Entry
            entry = ttk.Entry(scrollable_frame, width=15)
            entry.grid(row=r, column=c*2 + 1, padx=(0, 20), pady=5, sticky="ew")
            input_entries[feature] = entry

            feature_index += 1

        # Make entry columns expandable
        scrollable_frame.grid_columnconfigure(1, weight=1)
        scrollable_frame.grid_columnconfigure(3, weight=1)

    # Prediction Button
    predict_button = ttk.Button(content_frame, text="Predict Yield", command=predict_yield, style="TButton")
    predict_button.pack(pady=20, ipadx=10, ipady=5)

    # Output Display
    output_frame = ttk.Frame(content_frame)
    output_frame.pack(fill=tk.X, pady=10)

    output_label_desc = ttk.Label(output_frame, text="Predicted Yield:", font=(FONT_FAMILY, FONT_SIZE_LARGE))
    output_label_desc.pack(side=tk.LEFT, padx=(0, 10))

    output_yield_label = ttk.Label(output_frame, text="-", style="Output.TLabel")
    output_yield_label.pack(side=tk.LEFT)

    # Load Model on Startup
    if not load_model_and_scaler():
        messagebox.showerror("Startup Error", "Failed to load model or scaler. Closing application.")
        root.destroy()
        return

    # Start GUI event loop
    root.mainloop()


# --- Run Application ---
if __name__ == "__main__":
    create_gui()

