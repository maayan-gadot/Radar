import csv
import os
import re
from datetime import datetime

# Enter the folder:
filePath = r'C:\Program Files\GrafanaLabs\tempo_proj\data'

# Enter the file prefix: 
filePrefix = 'MainLog_'

# Regular expression to extract: timestamp, Radar(Y), BMC(A)
line_rx = re.compile(
    r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?).*?Mapped.*?'
    r'ExternalTrackKey=\d+\[(\d+)\],\s*BMCUniqueKey=\d+\[(\d+)\]'
)

# Process each file starting with the given prefix
for fileName in os.listdir(filePath):
    if fileName.startswith(filePrefix) and fileName.endswith('.txt'):
        full_txt_path = os.path.join(filePath, fileName)
        csvName = os.path.splitext(fileName)[0] + '.csv'
        csv_path = os.path.join(filePath, csvName)

        seen_pairs = set()

        with open(full_txt_path, "r") as file:
            lines = file.readlines()

        with open(csv_path, "w", newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Timestamp", "Epoch(ms)", "Radar Track ID", "BMC Track ID"])  # Header

            for line in lines:
                match = line_rx.search(line)
                if match:
                    timestamp_str, radar_y, bmc_a = match.groups()
                    key_pair = (radar_y, bmc_a)

                    if key_pair not in seen_pairs:
                        seen_pairs.add(key_pair)

                        # Convert timestamp to epoch milliseconds
                        try:
                            dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S.%f")
                        except ValueError:
                            dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
                        epoch_ms = int(dt.timestamp() * 1000)

                        writer.writerow([timestamp_str, epoch_ms, radar_y, bmc_a])

        print(fileName + ' - processed')
