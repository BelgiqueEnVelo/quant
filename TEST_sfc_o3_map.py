import numpy as np
import xarray as xr
from plot_sfc_cs import plot_sfc_cs

with np.load("GC_Output/eur_data_v2.npz") as data:
    f, ax, im_vec, cb = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), 100000*data['mean_sfc_O3'])
    f.savefig('test_plot_1.png',dpi=300,bbox_inches='tight')