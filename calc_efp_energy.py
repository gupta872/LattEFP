# -*- coding: utf-8 -*-
"""
Created on Mon Jun  1 17:10:44 2026

@author: SG
"""

import numpy as np
import configparser
import pylibefp
import contextlib
from mk_lattice import perpendicular_widths

b2a = 0.529177
a2b = 1.0 / b2a

def read_settings(filename):
    config = configparser.ConfigParser()
    config.read(filename)

    settings = {
        "elec_damp": config["settings"]["elec_damp"],
        "pol_damp": config["settings"]["pol_damp"],
        "disp_damp": config["settings"]["disp_damp"],
        "enable_cutoff": config.getboolean("settings", "enable_cutoff"),
        "enable_pbc": config.getboolean("settings", "enable_pbc"),
        "enable_pairwise": config.getboolean("settings", "enable_pairwise"),
        "symmetry": config.getboolean("settings", "symmetry"),
        "ligand" : config.getint("settings","ligand"),
        "print" : config.getint("settings", "print")
    }
    return settings

def calc_efp_energy(name, uniq, frags, frag_type, box, outfile, fragment_path="."):
    
    # one .efp per fragment type: {name} for a single type, else {name}_1, {name}_2, ...
    frag_names = [name if len(uniq) == 1 else f"{name}_{t}" for t in frag_type]
        
    efp = pylibefp.core.efp()
    efp.add_potential(frag_names, fragpath=str(fragment_path))
    efp.add_fragment(frag_names)
    
    coord_type = "points" 
    frag_coords=[]
    frag_order = []
    for frag in frags:
        frag_coord=[]
        order = []
        for j in range(len(frag)):
            #name = frag[j].name
            x = frag[j].x*a2b
            y = frag[j].y*a2b
            z = frag[j].z*a2b
            order.append(frag[j].name)
            frag_coord.append([x,y,z])
        frag_order.append(order)
        frag_coords.append(frag_coord)
        
    frag_coords = np.array(frag_coords)
    print(frag_coords)
    efp_options = read_settings('config.ini')
    #print(efp_options)
    for k in range(len(frag_coords)):
        #print(k,frag_coords[k,:3].ravel().tolist())
        efp.set_frag_coordinates(k, coord_type, frag_coords[k,:3].ravel().tolist())    
    
    print("Read frag coordinates!")
    
    if len(frags) == 2: # individual dimer calculations
        #efp_options['enable_cutoff'] = False
        #efp_options['enable_pbc'] = False
        efp_options['symmetry'] = False
    
    efp.prepare()
    
    if efp_options['enable_pbc']:
        # libefp limit: half the smallest face-to-face width (= min edge only for orthogonal boxes)
        max_cutoff = np.min(perpendicular_widths(*box))
        swf_cutoff = float(max_cutoff/2)
        xr_cutoff = np.min([swf_cutoff, 10.0])
        print(swf_cutoff*a2b,xr_cutoff*a2b)
        efp_options.update({'swf_cutoff':swf_cutoff*a2b})
        efp_options.update({'xr_cutoff':xr_cutoff*a2b})
        periodic_box = []
        for i in range(len(box)):
            if i<3:
                periodic_box.append(box[i]*a2b)
            else:
                periodic_box.append(box[i])
        print(periodic_box)
        efp.set_periodic_box(periodic_box)
    
    efp_options.update({'elec': True, 'pol': True, 'disp': True, 'xr' : True})
    efp.set_opts(efp_options)
    efp.compute(do_gradient=False)
    
    with open(outfile, "w", encoding="utf-8") as out:
        with contextlib.redirect_stdout(out):
            print(efp_options)
            efp.geometry_summary()
            efp.print_pairwise_energies()
            efp.energy_summary()
    
    energy = efp.get_energy()
    return energy
    
        