import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd
from pathlib import Path


# File paths
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPTS_DIR.parent
MODEL_PATH = SCRIPTS_DIR / "best_model.pkl"
DATA_PATH = PROJECT_DIR / "Dataset Files" / "Data.csv"

# The model was trained with the original CSV columns.
# The sample coordinates indicate that the CSV's LONGITUDE and LATITUDE
# values are swapped compared with standard geographic coordinates.
DATASET_COORDINATES_SWAPPED = True


# App color palette
BACKGROUND_COLOR = "#E8F1FA"
HEADER_COLOR = "#0D47A1"
HEADER_TEXT_COLOR = "#FFFFFF"
TEXT_COLOR = "#17324D"
GREEN_COLOR = "#218838"
YELLOW_COLOR = "#FFD43B"
RESULT_BACKGROUND = "#DDF5E5"
RESULT_BORDER = "#218838"


# Load the model and dataset
try:
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
except Exception as error:
    raise RuntimeError(
        f"Could not load the model or dataset: {error}"
    ) from error


# Check that the dataset has the columns needed by the app
required_columns = {
    "POSTED_BY",
    "UNDER_CONSTRUCTION",
    "RERA",
    "BHK_NO.",
    "BHK_OR_RK",
    "SQUARE_FT",
    "READY_TO_MOVE",
    "RESALE",
    "ADDRESS",
    "LONGITUDE",
    "LATITUDE",
}

missing_columns = required_columns.difference(df.columns)

if missing_columns:
    raise ValueError(
        "The dataset is missing required columns: "
        + ", ".join(sorted(missing_columns))
    )


# Make coordinate columns numeric before calculating address averages
df["LONGITUDE"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
df["LATITUDE"] = pd.to_numeric(df["LATITUDE"], errors="coerce")


# Calculate average stored coordinates for each address
location_data = (
    df.groupby("ADDRESS")[["LONGITUDE", "LATITUDE"]]
    .mean()
    .dropna()
)

addresses = sorted(
    str(address)
    for address in location_data.index
    if pd.notna(address)
)


def get_options(column):
    """Return sorted, unique, non-missing values for a dataset column."""
    values = df[column].dropna().unique().tolist()
    return sorted(values, key=lambda value: str(value))


# Create the application window
root = tk.Tk()
root.title("Real Estate Price Predictor")
root.geometry("620x790")
root.resizable(False, False)
root.configure(bg=BACKGROUND_COLOR)


# Configure widget styles
style = ttk.Style(root)
style.theme_use("clam")

style.configure(
    "TFrame",
    background=BACKGROUND_COLOR,
)

style.configure(
    "Header.TFrame",
    background=HEADER_COLOR,
)

style.configure(
    "TLabel",
    background=BACKGROUND_COLOR,
    foreground=TEXT_COLOR,
    font=("Arial", 9),
)

style.configure(
    "Title.TLabel",
    background=HEADER_COLOR,
    foreground=HEADER_TEXT_COLOR,
    font=("Arial", 18, "bold"),
)

style.configure(
    "Subtitle.TLabel",
    background=HEADER_COLOR,
    foreground="#E3F2FD",
    font=("Arial", 9),
)

style.configure(
    "TEntry",
    fieldbackground="#FFFFFF",
    foreground=TEXT_COLOR,
    padding=4,
)

style.configure(
    "TCombobox",
    fieldbackground="#FFFFFF",
    background="#FFFFFF",
    foreground=TEXT_COLOR,
    padding=4,
)

style.map(
    "TCombobox",
    fieldbackground=[("readonly", "#FFFFFF")],
    foreground=[("readonly", TEXT_COLOR)],
)

style.configure(
    "Step.TButton",
    background=YELLOW_COLOR,
    foreground=TEXT_COLOR,
    font=("Arial", 9, "bold"),
    padding=(7, 4),
)

style.map(
    "Step.TButton",
    background=[
        ("active", "#FFC107"),
        ("pressed", "#F9A825"),
    ],
)

style.configure(
    "Predict.TButton",
    background=GREEN_COLOR,
    foreground="#FFFFFF",
    font=("Arial", 11, "bold"),
    padding=(12, 7),
)

style.map(
    "Predict.TButton",
    background=[
        ("active", "#2E9D49"),
        ("pressed", "#176B2C"),
    ],
)


# Build the application layout
main_frame = ttk.Frame(root, padding=16)
main_frame.pack(fill="both", expand=True)

header_frame = ttk.Frame(
    main_frame,
    style="Header.TFrame",
    padding=11,
)
header_frame.pack(fill="x", pady=(0, 13))

ttk.Label(
    header_frame,
    text="Real Estate Price Predictor",
    style="Title.TLabel",
).pack(pady=(2, 5))

ttk.Label(
    header_frame,
    text="Enter property details to estimate its price in lacs.",
    style="Subtitle.TLabel",
).pack(pady=(0, 2))


form = ttk.Frame(main_frame)
form.pack(fill="x")
form.columnconfigure(1, weight=1)

inputs = {}


def add_dropdown(row, label, values):
    """Add a labeled dropdown that starts empty."""
    ttk.Label(form, text=label).grid(
        row=row,
        column=0,
        sticky="w",
        padx=5,
        pady=4,
    )

    display_values = [str(value) for value in values]

    dropdown = ttk.Combobox(
        form,
        values=display_values,
        state="readonly",
        width=35,
    )
    dropdown.grid(
        row=row,
        column=1,
        sticky="ew",
        padx=5,
        pady=4,
    )

    # Do not automatically select the first option.
    dropdown.set("")
    inputs[label] = dropdown
    return dropdown


def add_adjustable_number_input(
    row,
    label,
    step,
    decimals,
    minimum=None,
    maximum=None,
):
    """Add a blank numeric entry with minus and plus buttons."""
    ttk.Label(form, text=label).grid(
        row=row,
        column=0,
        sticky="w",
        padx=5,
        pady=4,
    )

    controls = ttk.Frame(form)
    controls.grid(
        row=row,
        column=1,
        sticky="ew",
        padx=5,
        pady=4,
    )

    entry = ttk.Entry(
        controls,
        width=22,
        justify="center",
    )
    inputs[label] = entry

    def adjust_value(direction):
        try:
            current_value = float(entry.get())
        except ValueError:
            current_value = 0.0

        new_value = current_value + step * direction

        if minimum is not None:
            new_value = max(minimum, new_value)

        if maximum is not None:
            new_value = min(maximum, new_value)

        entry.delete(0, tk.END)
        entry.insert(0, f"{new_value:.{decimals}f}")

    ttk.Button(
        controls,
        text="−",
        style="Step.TButton",
        width=2,
        command=lambda: adjust_value(-1),
    ).pack(side="left", padx=(0, 4))

    entry.pack(side="left", fill="x", expand=True)

    ttk.Button(
        controls,
        text="+",
        style="Step.TButton",
        width=2,
        command=lambda: adjust_value(1),
    ).pack(side="left", padx=(4, 0))

    return entry


# Categorical fields; all dropdowns start empty
add_dropdown(0, "Posted by", get_options("POSTED_BY"))
add_dropdown(1, "Property type", get_options("BHK_OR_RK"))


# Room count field; starts empty
room_label = ttk.Label(form, text="Number of BHK units")
room_label.grid(
    row=2,
    column=0,
    sticky="w",
    padx=5,
    pady=4,
)

room_controls = ttk.Frame(form)
room_controls.grid(
    row=2,
    column=1,
    sticky="w",
    padx=5,
    pady=4,
)

room_entry = ttk.Entry(
    room_controls,
    width=8,
    justify="center",
)
inputs["Number of rooms (BHK_NO.)"] = room_entry


def change_room_count(amount):
    """Increase or decrease the room count within the dataset range."""
    try:
        current_value = int(room_entry.get())
    except ValueError:
        current_value = 0

    max_rooms = pd.to_numeric(
        df["BHK_NO."],
        errors="coerce",
    ).max()

    if pd.isna(max_rooms):
        max_rooms = 1
    else:
        max_rooms = int(max_rooms)

    new_value = max(
        1,
        min(max_rooms, current_value + amount),
    )

    room_entry.delete(0, tk.END)
    room_entry.insert(0, str(new_value))


ttk.Button(
    room_controls,
    text="−",
    style="Step.TButton",
    width=2,
    command=lambda: change_room_count(-1),
).pack(side="left", padx=(0, 4))

room_entry.pack(side="left")

ttk.Button(
    room_controls,
    text="+",
    style="Step.TButton",
    width=2,
    command=lambda: change_room_count(1),
).pack(side="left", padx=(4, 0))


# Area field; starts empty
add_adjustable_number_input(
    row=3,
    label="Area in square feet (SQUARE_FT)",
    step=100,
    decimals=2,
    minimum=1,
)


# Binary dropdown fields; start empty
binary_options = ["No (0)", "Yes (1)"]

add_dropdown(4, "Under construction?", binary_options)
add_dropdown(5, "RERA registered?", binary_options)
add_dropdown(6, "Ready to move?", binary_options)
add_dropdown(7, "Resale property?", binary_options)


# Address dropdown; starts empty
add_dropdown(8, "Address", addresses)


# Coordinate fields; start empty
add_adjustable_number_input(
    row=9,
    label="Longitude",
    step=0.0001,
    decimals=6,
    minimum=-180,
    maximum=180,
)

add_adjustable_number_input(
    row=10,
    label="Latitude",
    step=0.0001,
    decimals=6,
    minimum=-90,
    maximum=90,
)


def update_room_label(event=None):
    """Update the room label based on the selected property type."""
    property_type = inputs["Property type"].get().upper()

    if property_type == "RK":
        room_label.config(text="Number of rooms (RK)")
    else:
        room_label.config(text="Number of BHK units")


inputs["Property type"].bind(
    "<<ComboboxSelected>>",
    update_room_label,
)


def fill_coordinates(event=None):
    """Fill geographic coordinates after an address is selected."""
    address = inputs["Address"].get()

    if not address or address not in location_data.index:
        return

    stored_longitude = float(
        location_data.loc[address, "LONGITUDE"]
    )
    stored_latitude = float(
        location_data.loc[address, "LATITUDE"]
    )

    if DATASET_COORDINATES_SWAPPED:
        geographic_longitude = stored_latitude
        geographic_latitude = stored_longitude
    else:
        geographic_longitude = stored_longitude
        geographic_latitude = stored_latitude

    longitude_entry = inputs["Longitude"]
    latitude_entry = inputs["Latitude"]

    longitude_entry.delete(0, tk.END)
    longitude_entry.insert(0, f"{geographic_longitude:.6f}")

    latitude_entry.delete(0, tk.END)
    latitude_entry.insert(0, f"{geographic_latitude:.6f}")


inputs["Property type"].bind(
    "<<ComboboxSelected>>",
    update_room_label,
)
inputs["Address"].bind(
    "<<ComboboxSelected>>",
    fill_coordinates,
)


def get_binary_value(label):
    """Convert a selected Yes/No choice to 1 or 0."""
    return 1 if inputs[label].get() == "Yes (1)" else 0


# Create the result box
result_card = tk.Frame(
    main_frame,
    bg=RESULT_BACKGROUND,
    highlightbackground=RESULT_BORDER,
    highlightthickness=2,
    padx=12,
    pady=9,
)
result_card.pack(fill="x", pady=(10, 8))

result_label = tk.Label(
    result_card,
    text="Your estimated price will appear here.",
    bg=RESULT_BACKGROUND,
    fg=TEXT_COLOR,
    font=("Arial", 10, "bold"),
    wraplength=520,
    justify="center",
)
result_label.pack()


def predict_price():
    """Validate inputs, prepare model features, and predict the price."""
    try:
        required_dropdowns = [
            "Posted by",
            "Property type",
            "Under construction?",
            "RERA registered?",
            "Ready to move?",
            "Resale property?",
            "Address",
        ]

        for label in required_dropdowns:
            if not inputs[label].get():
                raise ValueError(f"Please select a value for '{label}'.")

        number_of_rooms_text = inputs[
            "Number of rooms (BHK_NO.)"
        ].get().strip()

        if not number_of_rooms_text:
            raise ValueError("Please enter the number of rooms.")

        area_text = inputs[
            "Area in square feet (SQUARE_FT)"
        ].get().strip()

        if not area_text:
            raise ValueError("Please enter the property area.")

        longitude_text = inputs["Longitude"].get().strip()
        latitude_text = inputs["Latitude"].get().strip()

        if not longitude_text or not latitude_text:
            raise ValueError(
                "Please select an address or enter both coordinates."
            )

        number_of_rooms = int(number_of_rooms_text)
        area = float(area_text)
        geographic_longitude = float(longitude_text)
        geographic_latitude = float(latitude_text)

        if number_of_rooms <= 0:
            raise ValueError(
                "The number of rooms must be greater than zero."
            )

        if area <= 0:
            raise ValueError(
                "The area must be greater than zero."
            )

        if not -180 <= geographic_longitude <= 180:
            raise ValueError(
                "Longitude must be between -180 and 180."
            )

        if not -90 <= geographic_latitude <= 90:
            raise ValueError(
                "Latitude must be between -90 and 90."
            )

        # Convert standard geographic coordinates back to the
        # arrangement used by the original training dataset.
        if DATASET_COORDINATES_SWAPPED:
            dataset_longitude = geographic_latitude
            dataset_latitude = geographic_longitude
        else:
            dataset_longitude = geographic_longitude
            dataset_latitude = geographic_latitude

        input_values = {
            "POSTED_BY": inputs["Posted by"].get(),
            "UNDER_CONSTRUCTION": get_binary_value(
                "Under construction?"
            ),
            "RERA": get_binary_value("RERA registered?"),
            "BHK_NO.": number_of_rooms,
            "BHK_OR_RK": inputs["Property type"].get(),
            "SQUARE_FT": area,
            "READY_TO_MOVE": get_binary_value("Ready to move?"),
            "RESALE": get_binary_value("Resale property?"),
            "ADDRESS": inputs["Address"].get(),
            "LONGITUDE": dataset_longitude,
            "LATITUDE": dataset_latitude,
        }

        input_data = pd.DataFrame([input_values])

        # Match the feature names and order used by the saved model.
        if hasattr(model, "feature_names_in_"):
            expected_features = list(model.feature_names_in_)
            input_data = input_data.reindex(columns=expected_features)

            if input_data.isnull().any().any():
                missing_features = input_data.columns[
                    input_data.isnull().any()
                ].tolist()

                raise ValueError(
                    "The model requires feature values missing from "
                    f"the form: {missing_features}"
                )

        predicted_price = float(model.predict(input_data)[0])

        result_label.config(
            text=(
                f"Estimated price: {predicted_price:,.2f} lacs\n"
                "This estimate may differ from the actual sale price."
            ),
            fg=GREEN_COLOR,
        )

    except ValueError as error:
        messagebox.showerror("Check the inputs", str(error))
    except Exception as error:
        messagebox.showerror(
            "Prediction failed",
            f"An error occurred while predicting the price:\n{error}",
        )


ttk.Button(
    main_frame,
    text="Predict Price",
    style="Predict.TButton",
    command=predict_price,
).pack(pady=5)

root.mainloop()
