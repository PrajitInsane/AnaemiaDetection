import os
from collections import defaultdict

# Folder containing label txt files
LABEL_FOLDER = "Chula-RBC-12-Dataset-main/Label"

# Output summary file
OUTPUT_FILE = "dataset/count_summary.txt"

# Class names
class_names = {
    0: "Normal cell",
    1: "Macrocyte",
    2: "Microcyte",
    3: "Spherocyte",
    4: "Target cell",
    5: "Stomatocyte",
    6: "Ovalocyte",
    7: "Teardrop",
    8: "Burr cell",
    9: "Schistocyte",
    10: "Uncategorised",
    11: "Hypochromia",
    12: "Elliptocyte"
}

class_counts = defaultdict(int)
total_cells = 0
total_images = 0

# Read all label files
for file in os.listdir(LABEL_FOLDER):

    if file.endswith(".txt"):
        total_images += 1
        filepath = os.path.join(LABEL_FOLDER, file)

        with open(filepath, "r") as f:
            for line in f:
                parts = line.strip().split()

                if len(parts) != 3:
                    continue

                x, y, label = parts
                label = int(label)

                class_counts[label] += 1
                total_cells += 1


# Build summary text
summary = []
summary.append("Original Count Summary")
summary.append("=" * 40)
summary.append(f"Total images processed: {total_images}")
summary.append(f"Total cells detected: {total_cells}\n")
summary.append("Cells per class:")

for label in sorted(class_names.keys()):
    count = class_counts[label]
    summary.append(f"{class_names[label]}: {count}")

summary_text = "\n".join(summary)

# Print to terminal
print(summary_text)

# Save to file
with open(OUTPUT_FILE, "w") as f:
    f.write(summary_text)

print(f"\nSummary saved to {OUTPUT_FILE}")
