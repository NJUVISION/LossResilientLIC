from pathlib import Path

dataset_total_packet = 56800
channel = []
out_path = Path(__file__).parent / 'gilbert_channel/0/channel0.txt'
out_path.parent.mkdir(parents=True, exist_ok=True)
for i in range(dataset_total_packet):
    channel.append(0)
with open(out_path, 'w') as f:
    f.write(str(channel))
