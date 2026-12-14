from pathlib import Path
import json
from sim2net.packet_loss.gilbert_elliott import GilbertElliott

prhks = [
[ 0.417288193847740, 0.973672452311393, 0.620000000000000, 0.948571428571429],
]

target_pr = [15,] # target packet loss rate in percentage

dataset_total_packet = 56800
channel = 10 # number of channels for each prhk

def generate_txt(prhk, pe, time):
    ge = GilbertElliott(prhk)
    gilbert_channel = []
    for i in range(dataset_total_packet):
        pl = int(ge.packet_loss())
        gilbert_channel.append(pl)
    out_path = Path(__file__).parent / 'gilbert_channel' / pe / f'channel{time}.txt'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        f.write(str(gilbert_channel))



for i in range(len(prhks)):
    pe = ((1-prhks[i][3]) * prhks[i][1] + (1 - prhks[i][2]) * prhks[i][0]) / (prhks[i][0] + prhks[i][1])
    print("Pe: ", pe)
    for j in range(channel):
        generate_txt(prhks[i], str(target_pr[i]), j)

# check Pe
with open(Path(__file__).parent / 'gilbert_channel/15/channel2.txt') as f:
    gilbert_channel = json.load(f)
cout_0 = 0
cout_1 = 0
for i in gilbert_channel[:600]:
    if i == 0:
        cout_0 += 1
    else:
        cout_1 += 1
print("0:", cout_0 / (cout_0 + cout_1))
print("1:", cout_1 / (cout_0 + cout_1))
