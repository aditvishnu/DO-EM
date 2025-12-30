from datetime import datetime
from pathlib import Path

from .amin_gd import main as amin_main
from .doem_gd import main as doem_main


def main():

    Path("exp/gd_em").mkdir(exist_ok=True, parents=True)
    for i in range(100):
        print(i, datetime.now())
        doem_main(
            m=8,
            n=2,
            lr=1e-1,
            seed=0,
            numofepochs=30,
            in_file="seed" + str(i),
            out_file="exp/gd_em/doem_gd.csv",
        )

    for i in range(100):
        print(i, datetime.now())
        amin_main(
            m=8,
            n=2,
            lr=1e-1,
            seed=0,
            numofepochs=30,
            in_file="seed" + str(i),
            out_file="exp/gd_em/amin_gd.csv",
        )
