#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
collection of utility functions
some of them might be obsolete or never used
"""

#import sys
import math
#import os
#import re
import numpy as np
from copy import deepcopy
#from scipy.spatial.transform import Rotation as R

def move_2to1(atom1,atom2,atoms_tmp):
    dx = atoms_tmp[atom2].x-atoms_tmp[atom1].x
    dy = atoms_tmp[atom2].y-atoms_tmp[atom1].y
    dz = atoms_tmp[atom2].z-atoms_tmp[atom1].z

    if (dx!=0 or dy!=0 or dz!=0):
        atoms_tmp[atom2].x = atoms_tmp[atom2].x - np.rint(dx)
        atoms_tmp[atom2].y = atoms_tmp[atom2].y - np.rint(dy)
        atoms_tmp[atom2].z = atoms_tmp[atom2].z - np.rint(dz)
        #print(f"Moved atom {atom2}")
    #else:
        #print(f"Do not need to move atom {atom2}")
    

def pair_connect(atom1,atoms,bonded,moved,molecules):
    for atom2 in range(len(atoms)):
        if (atom1!=atom2) and (bonded[atom1][atom2] == 1) and (moved[atom2]!=1):
            move_2to1(atom1,atom2,atoms)
            moved[atom2] = 1
            if atom2 not in molecules: 
                molecules.append(atom2)
            pair_connect(atom2,atoms,bonded,moved,molecules)


def compute_com(atoms,com):
    #aproximate, without weighting by mass
    for i in range(len(atoms)):
        com[0] += atoms[i].x
        com[1] += atoms[i].y
        com[2] += atoms[i].z
    com[0] = com[0]/len(atoms)
    com[1] = com[1]/len(atoms)
    com[2] = com[2]/len(atoms)
    
def get_mass(name):
    
    masses = {
    'C': 12.011,
    'H': 1.008,
    'O': 15.999,
    'N': 14.007,
    'S': 32.06,
    'P': 30.974,
    'F': 18.998,
    'Cl': 35.45,
    'Br': 79.904,
    'I': 126.904
    }
    
    return masses[name]

def compute_mass_com(atoms,com=[0.0,0.0,0.0]):
    
    tot_mass=0.0
    for i in range(len(atoms)):
        
        com[0] += atoms[i].x * get_mass(atoms[i].name)
        com[1] += atoms[i].y * get_mass(atoms[i].name)
        com[2] += atoms[i].z * get_mass(atoms[i].name)
        
        tot_mass += get_mass(atoms[i].name)
        
    com[0] = com[0]/tot_mass
    com[1] = com[1]/tot_mass
    com[2] = com[2]/tot_mass
    return com
    
                  
def reorder_atoms(molecule0, molecule,a,b,c,alpha,beta,gamma, if_cart=0, cutoff=0.0001):
    if len(molecule0) != len(molecule):
        raise ValueError(
            "Cannot reorder molecules with different atom counts: "
            f"{len(molecule0)} and {len(molecule)}."
        )
    if not molecule0:
        return

    reference_distances = [[0.0] * len(molecule0) for _ in molecule0]
    molecule_distances = [[0.0] * len(molecule) for _ in molecule]
    for i in range(len(molecule0)):
        for j in range(i):
            reference_distances[i][j] = reference_distances[j][i] = distance_abc(
                molecule0[i], molecule0[j], a, b, c, alpha, beta, gamma, if_cart
            )
            molecule_distances[i][j] = molecule_distances[j][i] = distance_abc(
                molecule[i], molecule[j], a, b, c, alpha, beta, gamma, if_cart
            )

    def same_distance_fingerprint(reference_index, molecule_index):
        if molecule0[reference_index].name != molecule[molecule_index].name:
            return False

        for element in {atom.name for atom in molecule0}:
            reference = sorted(
                reference_distances[reference_index][i]
                for i, atom in enumerate(molecule0)
                if atom.name == element and i != reference_index
            )
            candidate = sorted(
                molecule_distances[molecule_index][i]
                for i, atom in enumerate(molecule)
                if atom.name == element and i != molecule_index
            )
            if len(reference) != len(candidate) or any(
                abs(ref_distance - atom_distance) > cutoff
                for ref_distance, atom_distance in zip(reference, candidate)
            ):
                return False
        return True

    candidates = [
        [
            j for j in range(len(molecule))
            if same_distance_fingerprint(i, j)
        ]
        for i in range(len(molecule0))
    ]
    if any(not matches for matches in candidates):
        raise ValueError("Could not match every atom while reordering the molecule.")

    mapping = {}
    used = set()

    def find_mapping():
        if len(mapping) == len(molecule0):
            return True

        best_reference = None
        best_candidates = None
        for reference_index in range(len(molecule0)):
            if reference_index in mapping:
                continue
            available = [
                molecule_index
                for molecule_index in candidates[reference_index]
                if molecule_index not in used
                and all(
                    abs(
                        reference_distances[reference_index][matched_reference]
                        - molecule_distances[molecule_index][matched_molecule]
                    ) <= cutoff
                    for matched_reference, matched_molecule in mapping.items()
                )
            ]
            if best_candidates is None or len(available) < len(best_candidates):
                best_reference = reference_index
                best_candidates = available
            if not available:
                return False

        for molecule_index in best_candidates:
            mapping[best_reference] = molecule_index
            used.add(molecule_index)
            if find_mapping():
                return True
            used.remove(molecule_index)
            del mapping[best_reference]
        return False

    if not find_mapping():
        raise ValueError(
            "Could not find a one-to-one geometry-preserving atom mapping "
            "between the molecules."
        )

    reordered = [deepcopy(molecule[mapping[i]]) for i in range(len(molecule0))]
    copy_atom_list(reordered, molecule)
            
def remove_identical_atoms(atoms,a,b,c,alpha,beta,gamma):
    cutoff_same = 0.0001
    done = 0
    while (done == 0) :
        N = len(atoms)
        done = 1
        for atom1 in range(N):
            to_pop = []
            for atom2 in reversed(range(atom1+1,N)):
                if (distance_abc(atoms[atom1],atoms[atom2],a,b,c,alpha,beta,gamma,0)<cutoff_same):
                    to_pop.append(atom2)
        
            if to_pop :
                for i in to_pop:
                    atoms.pop(i)
                done = 0
                break
             
            
def apply_pbc2(atoms,a,b,c,alpha,beta,gamma,cutoff,reorder,natom=0):
#    natom = 0  - do not know about molecules, do bonding analysis
#    natom > 0 gives the number of atoms in the molecule. the atoms are in the correct order
    #print_atoms(atoms,'Just checking','first.xyz')
    atoms_mol = []
    shob_atoms=[]
    molecules = []
    reorder=1 # for symmetric molecules, reorder=0
    # remove overlapping atoms (atoms with the same position)
    remove_identical_atoms(atoms,a,b,c,alpha,beta,gamma)
    N = len(atoms)

    if (natom == 0):
        bonded = [[0 for i in range(N)] for j in range(N)] 
        #np.zeros((len(atoms),len(atoms)))
        for atom1 in range(0,N):
            for atom2 in range(0,N):
                if (distance_abc(atoms[atom1],atoms[atom2],a,b,c,alpha,beta,gamma,0)<cutoff):
                    #bonded
                    bonded[atom1][atom2]=1
        #print(bonded)
        moved = [0 for i in range(N)] 
        moved[0] = 1

        mol = []
        nmol = 0
        for atom1 in range (0,N):
            mol.append(atom1)
            pair_connect(atom1,atoms,bonded,moved,mol)
            if len(mol) > 1:
                nmol += 1
                mol1 = deepcopy(mol)
                molecules.append(mol1)
                #print("Molecule n",mol1)
            mol.clear()
        print("Molecules", molecules)
    else :
        nmol = (N/natom)
        if (int(nmol) != nmol) :
            print("SOMETHING IS WRONG WITH ATOMS IN MOLECULES\n")
            exit()
        for i in range(int(nmol)) :
            mol = list(range(0+i*natom,natom+i*natom))
            mol1 = deepcopy(mol)
            molecules.append(mol1)
            mol.clear()
        
        # atoms_mol contains atoms ordered by molecules
    molecule = []
    molecule0 = []
    for mol in molecules :
        for atom in range(len(mol)) :
            append_1atom_list(molecule,atoms[mol[atom]])
        #print_atoms(mol, 'just checking', 'before_pbc_{str(.xyz')
        # molecule ready
        # save the first molecule in molecule0 for atom order matching
        if mol == molecules[0]:
            copy_atom_list(molecule,molecule0)
            #print_atoms(molecule, 'just checking', 'before_pbc.xyz')
        # reorder atoms in other molecules to match teh order in molecule0
        if reorder == 1:
            if mol != molecules[0]:
                #append_atom_list(shob_atoms,molecule)
                reorder_atoms(molecule0,molecule,a,b,c,alpha,beta,gamma)
        #append_atom_list(shob_atoms,molecule)
        #print_atoms(shob_atoms, 'just checking', 'out_of_box.xyz')
	    #move molecule to inside the box
        com = [0.0,0.0,0.0]
        compute_com(molecule,com)
        print("COM ", com)
        if np.rint(com[0])!= 0 or np.rint(com[1]) !=0 or np.rint(com[2])!= 0 :
            print("Shifting atoms for molecule ", mol)
            shift_atom_list(molecule,-np.rint(com[0]),-np.rint(com[1]),-np.rint(com[2]))
            
        # check if linear molecule
        check_linear_mol(molecule)
            
        append_atom_list(atoms_mol,molecule)
        molecule.clear()
    #print_atoms(shob_atoms, 'just checking', 'out_of_box.xyz')
    #frac_to_cart(atoms_mol,atoms_new,a,b,c,alpha,beta,gamma)
    #print_atoms(atoms_new,"cartisian atoms after pair_connect")
    return atoms_mol

def symm_oper(coord,symm):
    if symm == "x":
        coord_new = coord.x
    if symm == "-x":
        coord_new = -coord.x
    if symm == "1/2+x":
        coord_new = 0.5 + coord.x
    if symm == "1/2-x":
        coord_new = 0.5 - coord.x
    if symm =='1/3+x':
        coord_new=float(1/3)+coord.x
    if symm=='1/3-x':
        coord_new=float(1/3)-coord.x
    if symm=='2/3+x':
        coord_new=float(2/3)+coord.x
    if symm=='2/3-x':
        coord_new=float(2/3)-coord.x
        
    if symm == "y":
        coord_new = coord.y
    if symm == "-y":
        coord_new = -coord.y
    if symm == "1/2+y":
        coord_new = 0.5 + coord.y
    if symm == "1/2-y":
        coord_new = 0.5 - coord.y
    if symm =='1/3+y':
        coord_new=float(1/3)+coord.y
    if symm=='1/3-y':
        coord_new=float(1/3)-coord.y
    if symm=='2/3+y':
        coord_new=float(2/3)+coord.y
    if symm=='2/3-y':
        coord_new=float(2/3)-coord.y
        
    if symm=='x-y':
        coord_new=coord.x-coord.y
    if symm=='-x+y':
        coord_new=-coord.x+coord.y
    if symm=='1/3+x-y':
        coord_new=float(1/3)+coord.x-coord.y
    if symm=='1/3-x+y':
        coord_new=float(1/3)-coord.x+coord.y
    if symm=='2/3+x-y':
        coord_new=float(2/3)+coord.x-coord.y
    if symm=='2/3-x+y':
        coord_new=float(2/3)-coord.x+coord.y
        
    if symm == "z":
        coord_new = coord.z
    if symm == "-z":
        coord_new = -coord.z
    if symm == "1/2+z":
        coord_new = 0.5 + coord.z
    if symm == "1/2-z":
        coord_new = 0.5 - coord.z
    if symm =='1/3+z':
        coord_new=float(1/3)+coord.z
    if symm=='1/3-z':
        coord_new=float(1/3)-coord.z
    if symm=='2/3+z':
        coord_new=float(2/3)+coord.z
    if symm=='2/3-z':
        coord_new=float(2/3)-coord.z
    if symm == '1/6+z':
        coord_new=float(1/6)+coord.z
    if symm == '1/6-z':
        coord_new=float(1/6)-coord.z
    if symm == '5/6+z':
        coord_new=float(5/6)+coord.z
    if symm == '5/6-z':
        coord_new=float(5/6)-coord.z
        
    
    return coord_new
        
def symm_coord(coord, symm):
    
    coord_new=[0,0,0]
    for i in range(3):
        
        coord_new[i]=symm_oper(deepcopy(coord), symm[i])
        
    return coord_new[0], coord_new[1], coord_new[2]
def apply_symmetry(atoms,symm):
    atoms_new = deepcopy(atoms)
    for i in range(len(atoms)):
        atoms_new[i].x, atoms_new[i].y, atoms_new[i].z = symm_coord(atoms[i],symm)
        #atoms_new[i].y = symm_oper(atoms[i].y,symm[1])
        #atoms_new[i].z = symm_oper(atoms[i].z,symm[2])
    return atoms_new

def get_cell_matrix(a,b,c,alpha, beta, gamma):
    
    radian = 180/math.pi
    alpha_cos = math.cos(alpha/radian)
    #beta_sin = math.sin(beta/radian)
    beta_cos = math.cos(beta/radian)
    gamma_sin = math.sin(gamma/radian)
    gamma_cos = math.cos(gamma/radian)
    vecc_yz = (alpha_cos - beta_cos*gamma_cos)/gamma_sin
    vecc_zz = math.sqrt(1 - alpha_cos **2 - beta_cos**2 - gamma_cos**2 + 2*alpha_cos*beta_cos*gamma_cos)/gamma_sin
    
    veca = [a,0,0]
    vecb = [b*alpha_cos, b*gamma_sin, 0]
    vecc = [c * beta_cos, c*vecc_yz, c*vecc_zz]
    
    mat = np.transpose(np.array([veca, vecb, vecc]))
    
    return mat

def centre_coords(atoms, com):
    
    r = np.array((len(atoms),3))
    for i in range(len(atoms)):
        
        r[i,0] = atoms[i].x - com[0]
        r[i,1] = atoms[i].y - com[1]
        r[i,2] = atoms[i].z - com[2]
        
    return r

def get_rot_matrix(atoms_new, atoms_ref):
    
    com =[0.0, 0.0, 0.0]
    com_ref = compute_com(atoms_ref,com)
    com_new = compute_com(atoms_new,com)
    
    r_ref = centre_coords(atoms_ref, com_ref)
    r_new = centre_coords(atoms_new, com_new)
    
    rot_mat = r_new.T @ r_ref
    
    return rot_mat

"""def rot_to_euler(rot_mat):
    
    r = R.from_matrix(rot_mat)
    
    euler_angles = r.as_euler('zyx')
    
    return euler_angles

def euler_to_rot(euler):
    
    r = R.from_euler('ZYX', euler, degrees=False)
    
    return r.as_matrix()
"""
def create_atom_object(ID, coords):
    
    return Atom(f'{ID}', coords[0], coords[1], coords[2])

class Atom:
    def __init__(self,name = " ", x = 0.0, y=0.0, z=0.0):
        self.name = name
        self.x = x
        self.y = y
        self.z = z

    def print_atom(self):
        print("{0}  {1}  {2}  {3}".format(self.name,self.x,self.y,self.z))

    def scale_position(self,a,b,c):
        self.x = self.x*a
        self.y = self.y*b
        self.z = self.z*c
        
    def shift_atom(self,x,y,z):
        self.x = self.x+x
        self.y = self.y+y
        self.z = self.z+z
    
        
# class for named atom lists
class AtomList:
    def __init__(self,nick=""):
        self.nick=nick
        self.natoms = 0
        self.atoms = []
        
    def print_list(self):
        print (self.natoms)
        print (self.nick)
        for atomi in self.atoms:
            atomi.print_atom()
            
    def add_atom(self,atomi):
        self.natoms = self.natoms + 1
        self.atoms.append(atomi)
    
    def add_atoms(self,many_atoms):
        self.natoms = self.natoms + len(many_atoms)
        self.atoms.extend(many_atoms)
    
    def copy_list(self,other):
        other.natoms = self.natoms
        other.nick = self.nick
        for atomi in self.atoms:
            at = deepcopy(atomi)
            other.atoms.append(at)
        return other

    def scale_list(self,a,b,c):
        for atomi in self.atoms:
            atomi.scale_position(a,b,c)
            
    def rename_list(self,name):
        self.nick = name
        
        
class Fragment:
    
    def __init__(self, atoms, frag_id, name=""):
        
        self.atoms=atoms
        self.frag_id=frag_id
        self.name=name
        
    def _update_com(self):
        com = [0.0, 0.0, 0.0]
        compute_mass_com(self.atoms, com)   # your existing utility
        self.com = np.array(com)

    def shift(self, x, y, z):
        shift_atom_list(self.atoms, x, y, z)
        self._update_com()

    def scale(self, a, b, c):
        scale_atom_list(self.atoms, a, b, c)
        self._update_com()
    
            
def print_atoms(atoms,label="atoms",to_file="none"):
    print(len(atoms))
    print(label)
    #for atomi in atoms:
        #print('Just checking')
        #print("{0}  {1:12.6f}  {2:12.6f}  {3:12.6f}".format(atomi.name,atomi.x,atomi.y,atomi.z))
    if to_file!="none":
        with open(to_file,'w') as xyz:
            xyz.write("{0}\n".format(len(atoms)))
            xyz.write(label)
            xyz.write("\n")
            for atomi in atoms:
                xyz.write("{0}  {1:12.6f}  {2:12.6f}  {3:12.6f}\n".format(atomi.name,atomi.x,atomi.y,atomi.z))
    #else:
        #for atomi in atoms:
                #print("{0}  {1:12.6f}  {2:12.6f}  {3:12.6f}\n".format(atomi.name,atomi.x,atomi.y,atomi.z))
        
                
def copy_atom_list(atoms,atoms_new):
    if len(atoms_new)!= 0:
        for i in range(len(atoms_new)):
            atoms_new.pop()
    for atomi in atoms:
        atom_new = deepcopy(atomi)
        atoms_new.append(atom_new)
    return atoms_new

def append_atom_list(atoms,more_atoms):
    for atomi in more_atoms:
        atom_new = deepcopy(atomi)
        atoms.append(atom_new)
    return atoms

def append_1atom_list(atoms,atom):
    atom_new = deepcopy(atom)
    atoms.append(atom_new)
    return atoms
def scale_atom_list(atoms, a,b,c):
    for atomi in atoms:
        atomi.scale_position(a,b,c)
        
# this is not a real distance: will be wrong for non-orthogonal cells!
def distance(atom1,atom2,a=0,b=0,c=0):
    dx = atom1.x-atom2.x
    dy = atom1.y-atom2.y
    dz = atom1.z-atom2.z
    if a!=0:
        dx = dx - np.rint(dx/a)*a
    if b!=0:
        dy = dy - np.rint(dy/b)*b
    if c!=0:
        dz = dz - np.rint(dz/c)*c
    return math.sqrt(dx**2+dy**2+dz**2)
    
def shift_atom_list(atoms, x,y,z):
    for atomi in atoms:
        atomi.shift_atom(x,y,z)


def cart_to_frac(atoms_cart,atoms_frac,a,b,c,alpha=90.0,beta=90.0,gamma=90.0):
    radian = 180/math.pi
    alpha_cos = math.cos(alpha/radian)
    beta_sin = math.sin(beta/radian)
    beta_cos = math.cos(beta/radian)
    gamma_sin = math.sin(gamma/radian)
    gamma_cos = math.cos(gamma/radian)
    beta_term = (alpha_cos - beta_cos*gamma_cos) / gamma_sin
    gamma_term = math.sqrt(beta_sin**2 - beta_term**2)

    copy_atom_list(atoms_cart,atoms_frac)
    for i in range(len(atoms_cart)):
        atoms_frac[i].z = (atoms_cart[i].z/gamma_term) / c
        atoms_frac[i].y = ((atoms_cart[i].y - atoms_frac[i].z*c*beta_term)/gamma_sin) / b
        atoms_frac[i].x = (atoms_cart[i].x - atoms_frac[i].y*b*gamma_cos - atoms_frac[i].z*c*beta_cos) / a
    return atoms_frac

def frac_to_cart(atoms_frac,atoms_cart,a,b,c,alpha=90.0,beta=90.0,gamma=90.0):
    radian = 180/math.pi
    alpha_cos = math.cos(alpha/radian)
    beta_sin = math.sin(beta/radian)
    beta_cos = math.cos(beta/radian)
    gamma_sin = math.sin(gamma/radian)
    gamma_cos = math.cos(gamma/radian)
    beta_term = (alpha_cos - beta_cos*gamma_cos) / gamma_sin
    gamma_term = math.sqrt(beta_sin**2 - beta_term**2)

    copy_atom_list(atoms_frac,atoms_cart)
    for i in range(len(atoms_frac)):
        atoms_cart[i].z = atoms_frac[i].z*gamma_term*c
        atoms_cart[i].y = atoms_frac[i].y*b*gamma_sin + atoms_frac[i].z*c*beta_term
        atoms_cart[i].x = atoms_frac[i].x*a + atoms_frac[i].y*b*gamma_cos + atoms_frac[i].z*c*beta_cos
    return atoms_cart

def distance_abc(atom1,atom2,a,b,c,alpha,beta,gamma, if_cart=1):
    # if_cart = 1 for cartesian coords and 0 for fractional
    radian = 180/math.pi
    alpha_cos = math.cos(alpha/radian)
    beta_sin = math.sin(beta/radian)
    beta_cos = math.cos(beta/radian)
    gamma_sin = math.sin(gamma/radian)
    gamma_cos = math.cos(gamma/radian)
    beta_term = (alpha_cos - beta_cos*gamma_cos) / gamma_sin
    gamma_term = math.sqrt(beta_sin**2 - beta_term**2)

    at1 = deepcopy(atom1)
    at2 = deepcopy(atom2)
    
    if if_cart == 1 :
        at1.z = (atom1.z/gamma_term) / c
        at1.y = ((atom1.y - at1.z*c*beta_term)/gamma_sin) / b
        at1.x = (atom1.x - at1.y*b*gamma_cos - at1.z*c*beta_cos) / a
        at2.z = (atom2.z/gamma_term) / c
        at2.y = ((atom2.y - at2.z*c*beta_term)/gamma_sin) / b
        at2.x = (atom2.x - at2.y*b*gamma_cos - at2.z*c*beta_cos) / a
    
    frdx = at1.x-at2.x
    frdy = at1.y-at2.y
    frdz = at1.z-at2.z
    frdx = frdx - np.rint(frdx)
    frdy = frdy - np.rint(frdy)
    frdz = frdz - np.rint(frdz)
    
    dz = frdz*gamma_term*c
    dy = frdy*b*gamma_sin + frdz*c*beta_term
    dx = frdx*a + frdy*b*gamma_cos + frdz*c*beta_cos
    
    return math.sqrt(dx**2+dy**2+dz**2)
    
"""
def find_molecules(atoms,a,b,c,alpha,beta,gamma,cut_off=1.5):
    #print("Arguments passed to find mols")
    #print_atoms(atoms)
    pairs = np.zeros((len(atoms),len(atoms)))
    for atomi in atoms:
        for atomj in atoms:
            pairs[atoms.index(atomi),atoms.index(atomj)] = distance_abc(atomi,atomj,a,b,c,alpha,beta,gamma)
            #print(atomi, atomj, pairs[atoms.index(atomi),atoms.index(atomj)])
#    print(pairs)
    nmol_old = len(atoms)
    nmol_new = len(atoms)
    natoms = len(atoms)
    mol_old = [[] for i in range(natoms)]
    for i in range(natoms):
        mol_old[i].append(i) 
    mol_new = deepcopy(mol_old)
    #print mol_old
    #print (mol_new)

    # find neigthbors
    for n in range(nmol_old):
        for j in range(n+1,natoms):
            if pairs[n,j]<cut_off:
                mol_new[n].append(j)
    #print (mol_new)

    nmol_old = 100
    while nmol_new!=nmol_old:
        nmol_old = nmol_new
        mol_old = deepcopy(mol_new)
        to_remove = []
#        for n in reversed(range(nmol_old)):
#            if len(mol_old[n])>0:
#                for j in range(len(mol_old[n])):
#                    for k in reversed(range(n)):
#                        for m in range(len(mol_old[k])):
#                            if mol_old[n][j]==mol_old[k][m]:
#                                mol_new[k].extend(mol_old[n])
#                                to_remove.append(n)
        for n in reversed(range(nmol_old)):
            if len(mol_old[n])>0:
                for k in reversed(range(n)):
                    if len(mol_old[k])>0:
                        for j in range(len(mol_old[n])):
                            for m in range(len(mol_old[k])):
                                if mol_old[n][j]==mol_old[k][m]:
                                    mol_new[n].extend(mol_old[k])
                                    to_remove.append(k)

                                
        # cleans mol_new
        nmol_new = len(mol_new)
        #print "nmol_new = {0}".format(nmol_new)
        for n in range(len(mol_new)):
            seen = set()
            uniq = []
            for s in mol_new[n]:                    
                if s not in seen:
                    uniq.append(s)
                    seen.add(s)
            mol_new[n] = deepcopy(uniq)
            mol_new[n].sort()

        #print (mol_new)
        #for i in range(len(mol_new)):
        #    print (len(mol_new[i]))

        # cleans to_remove list
        for n in range(len(to_remove)):
            seen = set()
            uniq = []
            for s in to_remove:                    
                if s not in seen:
                    uniq.append(s)
                    seen.add(s)
            to_remove = deepcopy(uniq)
            to_remove.sort()
        #print "to_remove = {0}".format(to_remove)

        # deletes repeating elements from mol_new  
        for n in reversed(range(nmol_new)):
            for k in to_remove:
                if n==k:
                    if mol_new[n]:
                        mol_new[n].pop()
                        mol_new.pop(n)
                        nmol_new = nmol_new - 1
        
    #print ("nmol_new = {0}".format(nmol_new))
    #print (mol_new)
        #for i in range(len(mol_new)):
        #    print len(mol_new[i])
        
    
    mol = [[] for i in range(nmol_new)]
    for i in range(nmol_new):
        for k in range(len(mol_new[i])):
            mol[i].append(atoms[mol_new[i][k]]) 
        
    print ("\n MOLECULES ")
    for i in range(nmol_new):
        print_atoms(mol[i],"Molecule {0}".format(i))
        
    return mol
"""

def find_molecules(atoms, a, b, c, alpha, beta, gamma, cut_off=1.5):
    """
    Group atoms into molecules based on interatomic distances.

    Args:
        atoms:            List of Atom objects in Cartesian coordinates.
        a, b, c:          Unit cell lengths.
        alpha, beta, gamma: Unit cell angles.
        cut_off:          Distance threshold (Angstrom) for bonded atoms.

    Returns:
        List of molecules, each a list of Atom objects.
    """
    natoms = len(atoms)

    # --- build pairwise distance matrix ---
    pairs = np.zeros((natoms, natoms))
    for i, atomi in enumerate(atoms):
        for j, atomj in enumerate(atoms):
            pairs[i, j] = distance_abc(atomi, atomj, a, b, c, alpha, beta, gamma)

    # --- initialise: each atom is its own fragment ---
    fragments = [[i] for i in range(natoms)]

    # --- add bonded neighbours ---
    for i in range(natoms):
        for j in range(i + 1, natoms):
            if pairs[i, j] < cut_off:
                fragments[i].append(j)

    # --- merge fragments that share an atom ---
    changed = True
    while changed:
        changed = False
        for i in range(len(fragments)):
            for j in range(i + 1, len(fragments)):
                # check if fragments i and j share any atom index
                if set(fragments[i]) & set(fragments[j]):
                    fragments[i] = sorted(set(fragments[i]) | set(fragments[j]))
                    fragments[j] = []
                    changed = True

        # remove empty fragments
        fragments = [f for f in fragments if f]

    # --- build molecule lists from atom indices ---
    molecules = []
    for frag in fragments:
        molecules.append([atoms[k] for k in frag])

    print("\nMOLECULES")
    for i, mol in enumerate(molecules):
        print_atoms(mol, f"Molecule {i}")

    return molecules

def super_cell(small_list,super_list,na,nb,nc,a,b,c,alpha=90.0,beta=90.0,gamma=90.0):
    # small_list is in cartesian coords
    small_frac = []
    cart_to_frac(small_list,small_frac,a,b,c,alpha,beta,gamma)
    super_frac = []
    copy_atom_list(small_frac,super_frac)
    tmp_list = []
    copy_atom_list(small_frac,tmp_list)
    #ncell = na*nb*nc
    #tmp_atom = Atom()
    for i in range(na):
        for j in range(nb):
            for k in range(nc):
                # original cell
                if (i==0 and j==0 and k==0):
                    # do nothing
                    print("skip i,j,k =",i,j,k,)
                else:
                    #print("i,j,k=",i,j,k)
                    copy_atom_list(small_frac,tmp_list)
                    shift_atom_list(tmp_list, i,j,k)
                    append_atom_list(super_frac,tmp_list)
    #print_atoms(super_frac,"Super_frac ")
    
    # convert super list to cartesian coords
    #super_list = []
    frac_to_cart(super_frac,super_list,a,b,c,alpha,beta,gamma)
    #copy_atom_list(super_frac,super_list)
    return super_list
               
def check_linear_mol(molecule):
    linear = 1
    vectors = []
    for i in range(len(molecule)):
        if linear == 1:
            for j in range(i+1, len(molecule)):
                if linear == 1:
                    vec = np.array([molecule[j].x - molecule[i].x, molecule[j].y - molecule[i].y, molecule[j].z - molecule[i].z])
                    vectors.append(vec)
                    #print(i,j,vec)
                    if len(vectors) > 1:
                        for k in range(len(vectors)-1):
                            rx = vectors[k][0]/vectors[-1][0]
                            ry = vectors[k][1]/vectors[-1][1]
                            rz = vectors[k][2]/vectors[-1][2]
                            #print(rx,ry,rz)
                            if abs(rx - ry) < 1.0e-08 and  abs(rx - rz) < 1.0e-08 and abs(ry - rz) < 1.0e-08:   # collinear
                                continue
                            else:
                                linear = 0
                                break
    # add dummy atom in linear molecule
    if linear == 1:
        print("Linear molecule detected")
        # find largest distance between atoms
        dist_max = 0.0
        pair = [-1,-1]
        for i in range(len(molecule)):
            for j in range(i+1, len(molecule)):
                dx = molecule[j].x - molecule[i].x 
                dy = molecule[j].y - molecule[i].y 
                dz = molecule[j].z - molecule[i].z
                dist = np.sqrt(dx**2 + dy**2 + dz**2)
                if dist > dist_max:
                    dist_max = dist
                    pair = [i,j]
        p1 = np.array([molecule[pair[0]].x, molecule[pair[0]].y, molecule[pair[0]].z])
        p2 = np.array([molecule[pair[1]].x, molecule[pair[1]].y, molecule[pair[1]].z])
        
        midpoint = (p1 + p2)/2
        # one of many vectors normal to molecule's axis
        a = midpoint[0]
        b = p1[1]
        c = p2[2]
        # check 
        normvec = np.array([a,b,c])
        npdot = np.dot(p2-p1,normvec)
        if abs(npdot) > 1.0e-8:
            print(f"WARNING!!! dot product is not zero! {npdot:2.8f}")
        dummy = Atom("DUMMY",a,b,c)
        molecule.insert(0,dummy)
        print(f"dummy atom added {a:2.6f} {b:2.6f} {c:2.6f}")
    else:
        print("Nonlinear molecule, nothing to be done")

        

                    
                
                

        
                
