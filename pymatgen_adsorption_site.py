#!/usr/bin/env python3

import numpy as np
from pymatgen.core import Structure

# ============================================================
# USER SETTINGS
# ============================================================

POSCAR = "POSCAR"

# Metal elements present in your cluster
METALS = ["Au", "Ag", "Cd", "Hg", "Pt", "Pd"]

# Distance criteria
BRIDGE_MAX_DISTANCE = 4.0     # maximum metal-metal distance for bridge
HOLLOW_MAX_DISTANCE = 4.0    # maximum pair distance for hollow triangle

# Height above metal atoms for the generated adsorption site
ADS_HEIGHT = 2.0

# ============================================================
# READ POSCAR
# ============================================================

structure = Structure.from_file(POSCAR)

print("\nStructure loaded:")
print(structure.composition)
print("Total atoms =", len(structure))


# ============================================================
# FIND METAL ATOMS
# ============================================================

metal_indices = []

for i, site in enumerate(structure):
    if site.specie.symbol in METALS:
        metal_indices.append(i)

print("\nMetal atoms found:")
for i in metal_indices:
    print(
        "Index:",
        i,
        "Element:",
        structure[i].specie,
        "Position:",
        structure[i].coords
    )

if len(metal_indices) == 0:
    raise RuntimeError("No metal atoms found. Check METALS list.")


# ============================================================
# GET METAL COORDINATES
# ============================================================

metal_coords = np.array([
    structure[i].coords for i in metal_indices
])


# ============================================================
# DETERMINE SURFACE NORMAL
# ============================================================
# For a graphene-supported cluster, assume z is the surface normal.

z_values = metal_coords[:, 2]

# Average metal height
mean_z = np.mean(z_values)

print("\nAverage metal Z =", mean_z)


# ============================================================
# TOP SITES
# ============================================================
# Top site = directly above a metal atom

top_sites = []

for i, coord in zip(metal_indices, metal_coords):

    x, y, z = coord

    site = np.array([
        x,
        y,
        z + ADS_HEIGHT
    ])

    top_sites.append(site)

    print(
        f"\nTOP site above metal {i}"
        f"\nXYZ = {site}"
    )


# ============================================================
# BRIDGE SITES
# ============================================================
# Bridge = midpoint between two metal atoms

bridge_sites = []

for a in range(len(metal_indices)):

    for b in range(a + 1, len(metal_indices)):

        i = metal_indices[a]
        j = metal_indices[b]

        r1 = metal_coords[a]
        r2 = metal_coords[b]

        distance = np.linalg.norm(r1 - r2)

        # Only consider reasonably close metal atoms
        if distance <= BRIDGE_MAX_DISTANCE:

            midpoint = (r1 + r2) / 2.0

            site = np.array([
                midpoint[0],
                midpoint[1],
                midpoint[2] + ADS_HEIGHT
            ])

            bridge_sites.append(
                (i, j, distance, site)
            )

            print(
                f"\nBRIDGE site between metals {i}-{j}"
                f"\nMetal distance = {distance:.3f} Å"
                f"\nXYZ = {site}"
            )


# ============================================================
# HOLLOW SITES
# ============================================================
# Hollow = center of a triangle formed by three metal atoms
#
# We use the centroid of the three metal atoms.

hollow_sites = []

for a in range(len(metal_indices)):

    for b in range(a + 1, len(metal_indices)):

        for c in range(b + 1, len(metal_indices)):

            i = metal_indices[a]
            j = metal_indices[b]
            k = metal_indices[c]

            r1 = metal_coords[a]
            r2 = metal_coords[b]
            r3 = metal_coords[c]

            d12 = np.linalg.norm(r1 - r2)
            d13 = np.linalg.norm(r1 - r3)
            d23 = np.linalg.norm(r2 - r3)

            # All three atoms must be reasonably close
            if (
                d12 <= HOLLOW_MAX_DISTANCE
                and d13 <= HOLLOW_MAX_DISTANCE
                and d23 <= HOLLOW_MAX_DISTANCE
            ):

                centroid = (r1 + r2 + r3) / 3.0

                site = np.array([
                    centroid[0],
                    centroid[1],
                    centroid[2] + ADS_HEIGHT
                ])

                hollow_sites.append(
                    (i, j, k, d12, d13, d23, site)
                )

                print(
                    f"\nHOLLOW site: metals {i}-{j}-{k}"
                    f"\nDistances = "
                    f"{d12:.3f}, {d13:.3f}, {d23:.3f} Å"
                    f"\nXYZ = {site}"
                )


# ============================================================
# SAVE SITE COORDINATES
# ============================================================

np.savetxt(
    "top_sites.dat",
    np.array(top_sites),
    fmt="%.8f",
    header="X Y Z"
)

if bridge_sites:

    bridge_xyz = np.array([
        x[3] for x in bridge_sites
    ])

    np.savetxt(
        "bridge_sites.dat",
        bridge_xyz,
        fmt="%.8f",
        header="X Y Z"
    )

if hollow_sites:

    hollow_xyz = np.array([
        x[6] for x in hollow_sites
    ])

    np.savetxt(
        "hollow_sites.dat",
        hollow_xyz,
        fmt="%.8f",
        header="X Y Z"
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print("Number of metal atoms :", len(metal_indices))
print("Top sites             :", len(top_sites))
print("Bridge sites          :", len(bridge_sites))
print("Hollow sites          :", len(hollow_sites))

print("\nFiles generated:")

print("  top_sites.dat")

if bridge_sites:
    print("  bridge_sites.dat")

if hollow_sites:
    print("  hollow_sites.dat")

print("\nDone.")
