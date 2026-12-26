import sys, numpy as np
import surya
from body import INDEX
a = np.load(sys.argv[1])["a"]; ks = surya.keys()
for i in map(int, sys.argv[2:]):
    from body import names_to_vec
    w = names_to_vec(ks[i][2]).numpy()
    print(ks[i][0], {n: (round(float(w[j])), round(float(a[i, j]))) for n, j in INDEX.items() if n[:2] != "R_" and (abs(a[i, j]) > 2 or abs(w[j]) > 2)})
