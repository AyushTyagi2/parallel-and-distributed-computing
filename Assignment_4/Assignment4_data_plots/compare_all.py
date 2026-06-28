import pandas as pd
import matplotlib.pyplot as plt

algs = ["BT","PIPE","TP","TT","MPI"]

rows=[]
alg_index=0
count=0

with open("results_compareall.txt") as f:
    for line in f:

        if line.strip()=="p size time":
            continue

        parts=line.split()
        if len(parts)!=3:
            continue

        p,size,time = int(parts[0]), int(parts[1]), float(parts[2])

        rows.append([algs[alg_index],p,size,time])

        count+=1
        if count==24:
            count=0
            alg_index+=1

df=pd.DataFrame(rows,columns=["alg","p","size","time"])

print("Algorithms detected:",df.alg.unique())

# ---------- SIZE SCALING ----------
# ---------- SIZE SCALING ----------
for p in sorted(df.p.unique()):
    plt.figure()
    sub=df[df.p==p]

    for alg in sub.alg.unique():
        d=sub[sub.alg==alg].sort_values("size")

        # skip incomplete data
        if len(d) < 2:
            continue

        plt.plot(d["size"].values, d["time"].values,
                 marker='o', label=alg)

    plt.xscale("log")
    plt.xlabel("Message Size")
    plt.ylabel("Time")
    plt.title(f"Size Scaling (P={p})")
    plt.legend()
    plt.grid()
    plt.savefig(f"size_P{p}.png")


# ---------- PROCESS SCALING ----------
for s in sorted(df.size.unique()):
    plt.figure()
    sub=df[df.size==s]

    for alg in sub.alg.unique():
        d=sub[sub.alg==alg].sort_values("p")

        if len(d) < 2:
            continue

        plt.plot(d["p"].values, d["time"].values,
                 marker='o', label=alg)

    plt.xlabel("Processes")
    plt.ylabel("Time")
    plt.title(f"Process Scaling (Size={s})")
    plt.legend()
    plt.grid()
    plt.savefig(f"proc_{s}.png")
