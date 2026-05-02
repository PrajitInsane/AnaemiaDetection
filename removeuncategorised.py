import os

base_path = "dataset/labels"

for split in ["train", "val"]:
    folder_path = os.path.join(base_path, split)

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)

            with open(file_path, "r") as f:
                lines = f.readlines()

            updated_lines = []
            for line in lines:
                parts = line.strip().split()

                if len(parts) == 0:
                    continue

                # Modify class IDs
                if parts[0] == "11":
                    parts[0] = "10"
                elif parts[0] == "12":
                    parts[0] = "11"

                updated_lines.append(" ".join(parts) + "\n")

            with open(file_path, "w") as f:
                f.writelines(updated_lines)

print("Done remapping class IDs (11→10, 12→11).")