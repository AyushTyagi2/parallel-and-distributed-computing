import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = "data"
OUT_DIR  = "plots"

os.makedirs(OUT_DIR, exist_ok=True)

def plot_file(filepath, qname):
    try:
        df = pd.read_csv(filepath, sep=None, engine='python')


        x = pd.to_numeric(df.iloc[:,0], errors='coerce')
        y = pd.to_numeric(df.iloc[:,1], errors='coerce')

        mask = (~x.isna()) & (~y.isna())
        x = x[mask]
        y = y[mask]

        

        # Extract number of processes from filename
        # g_lin_8.csv → p = 8
        p = int(os.path.basename(filepath).split("_")[-1].split(".")[0])

        # ---------- TIME PLOT ----------
        plt.figure()
        plt.loglog(x, y, marker='o')

        plt.xlabel("Message Size (Bytes)")
        plt.ylabel("Time (sec)")
        plt.title(f"{qname} : {os.path.basename(filepath)}")

        plt.grid(True, which="both", ls="--")

        save_path = os.path.join(
            OUT_DIR,
            f"{qname}_{os.path.basename(filepath)}.png"
        )

        plt.savefig(save_path, dpi=300)
        plt.close()

        # ---------- BANDWIDTH ----------
        bw = (p-1) * x / y

        plt.figure()
        plt.semilogx(x, bw, marker='o')

        plt.xlabel("Message Size (Bytes)")
        plt.ylabel("Effective Bandwidth (Bytes/sec)")
        plt.title(f"Bandwidth : {qname} p={p}")

        plt.grid(True, which="both", ls="--")

        save_path = os.path.join(
            OUT_DIR,
            f"{qname}_{os.path.basename(filepath)}_bw.png"
        )

        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"✔ Plotted {filepath}")

    except Exception as e:
        print(f"✘ Failed for {filepath} : {e}")



def walk_all_questions():

    for q in sorted(os.listdir(BASE_DIR)):

        qpath = os.path.join(BASE_DIR, q)

        if not os.path.isdir(qpath):
            continue

        print(f"\n--- Processing {q} ---")

        # Create TWO separate figures properly
        fig_time, ax_time = plt.subplots()
        fig_bw,   ax_bw   = plt.subplots()

        ax_time.set_title(f"{q} : Time vs Message Size")
        ax_time.set_xlabel("Message Size (Bytes)")
        ax_time.set_ylabel("Time (sec)")
        ax_time.grid(True, which="both", ls="--")

        ax_bw.set_title(f"{q} : Bandwidth vs Message Size")
        ax_bw.set_xlabel("Message Size (Bytes)")
        ax_bw.set_ylabel("Effective Bandwidth (Bytes/sec)")
        ax_bw.grid(True, which="both", ls="--")

        plotted = False

        for file in os.listdir(qpath):

            if not (file.endswith(".csv") or file.endswith(".dat")):
                continue

            try:
                fpath = os.path.join(qpath, file)

                df = pd.read_csv(fpath, sep=None, engine='python')
                df = df.apply(pd.to_numeric, errors='coerce').dropna()

                x = df.iloc[:,0].astype(float)
                y = df.iloc[:,1].astype(float)

                p = int(file.split("_")[-1].split(".")[0])
                label = file.replace(".csv","")

                # -------- TIME PLOT --------
                ax_time.loglog(x, y, marker='o', label=label)

                # -------- BANDWIDTH --------
                bw = (p-1) * x / y
                ax_bw.semilogx(x, bw, marker='o', label=label)

                plotted = True

            except Exception as e:
                print(f"✘ Failed for {file} : {e}")

        if plotted:

            ax_time.legend()
            fig_time.savefig(os.path.join(OUT_DIR, f"{q}_time.png"), dpi=300)
            plt.close(fig_time)

            ax_bw.legend()
            fig_bw.savefig(os.path.join(OUT_DIR, f"{q}_bw.png"), dpi=300)
            plt.close(fig_bw)

            print(f"✔ Saved {q}_time.png and {q}_bw.png")

if __name__ == "__main__":
    walk_all_questions()
