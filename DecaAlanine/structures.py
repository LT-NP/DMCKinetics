"""PCCA+ groups of the DMC generator and VMD renders of their MD structures.

DMC walkers have no atoms, so each group is illustrated by the MD frames with
the highest PCCA+ scores. Rendering requires VMD.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import mdtraj as md
import numpy as np
from PIL import Image, ImageChops
from py_molkin.util.pcca import pcca

STATE_COLOR_ID = 23


def helix_counts(angles):
    """Helix-like (phi, psi) pairs among the eight interior residues."""
    phi_degrees = np.degrees(angles[:, :8])
    psi_degrees = np.degrees(angles[:, 8:])
    return np.sum(
        (phi_degrees > -100) & (phi_degrees < -30) & (psi_degrees > -80) & (psi_degrees < -10),
        axis=1,
    )


def select_group_frames(model, walkers, md_angles, n_states, samples_per_state):
    """PyMolKin PCCA+ on the walkers; its rotation scores the MD frames."""
    walker_modes, phases, imaginary = model.real_modes(walkers, n_states)
    # Evaluate the MD frames with the phases fixed on the walkers, so both see the same real functions.
    md_modes = (model.evaluate(md_angles, n_states) * phases).real
    md_modes[:, 0] = 1.0
    walker_scores, rotation = pcca(walker_modes, n_states)
    md_scores = md_modes @ rotation
    selected_rows = np.argsort(md_scores, axis=0)[::-1][:samples_per_state].T  # (groups, samples)

    print(f"Unique features {len(model.basis.omega)}, retained rank {model.rank}; "
          f"largest imaginary fraction {imaginary[1:].max():.1e}")
    print("Dominant DMC walkers:", np.bincount(walker_scores.argmax(axis=1), minlength=n_states))
    print("Dominant MD frames:  ", np.bincount(md_scores.argmax(axis=1), minlength=n_states))
    for state, rows in enumerate(selected_rows):
        print(f"Group {state}: selected MD scores {md_scores[rows, state].min():.2f}-"
              f"{md_scores[rows, state].max():.2f}")
    return selected_rows


def state_colors(n_states):
    """tab10 colors in group order."""
    return ListedColormap(plt.get_cmap("tab10").colors[:n_states])(np.arange(n_states))[:, :3]


def render_topology(structure_file):
    """Use protein/PDB names without changing atoms, bonds, or positions."""
    # VMD does not identify residues with the GROMACS terminal names NALA and CALA as protein.
    topology = md.load(structure_file).topology
    for residue in topology.residues:
        residue.name = "ALA"
    for atom in topology.atoms:
        if atom.name == "OC1":
            atom.name = "O"
        elif atom.name == "OC2":
            atom.name = "OXT"
    return topology


def read_frames(coordinate_file, frames):
    """Coordinates (nm) of the given XTC frames."""
    with md.formats.XTCTrajectoryFile(str(coordinate_file)) as handle:
        positions = []
        for frame in frames:
            handle.seek(int(frame))
            positions.append(handle.read(1)[0][0])
    return np.stack(positions)


def orient(positions, backbone, end_atoms):
    """Principal backbone axis along x, N-terminus on the left; a proper rotation."""
    reference = positions[backbone]
    centered = reference - reference.mean(axis=0)
    rotation = np.linalg.svd(centered, full_matrices=False)[2]
    if np.linalg.det(rotation) < 0:
        rotation[2] *= -1
    if (positions[end_atoms[1]] - positions[end_atoms[0]]) @ rotation[0] < 0:
        rotation[[0, 2]] *= -1
    return ((positions - reference.mean(axis=0)) @ rotation.T).astype(np.float32)


def aligned_group(md_dir, topology, run_ids, xtc_frames, angles, atom_quads):
    """Superpose one group's MD frames on its first frame, checking the torsions."""
    positions = np.empty((len(run_ids), topology.n_atoms, 3), dtype=np.float32)
    for run in np.unique(run_ids):
        rows = np.flatnonzero(run_ids == run)
        positions[rows] = read_frames(md_dir / f"run{run}" / "noPBC.xtc", xtc_frames[rows])
    trajectory = md.Trajectory(positions, topology)
    error = (md.compute_dihedrals(trajectory, atom_quads) - angles + np.pi) % (2.0 * np.pi) - np.pi
    if np.max(np.abs(error)) > 2.0e-4:
        raise RuntimeError("The coordinates do not agree with the saved torsions.")
    backbone = topology.select("backbone")
    end_atoms = topology.select("name CA")[[0, -1]]
    # Put the first frame's chain along x with the N-terminus left, then superpose the others on it.
    trajectory.xyz[0] = orient(trajectory.xyz[0], backbone, end_atoms)
    trajectory.superpose(trajectory, frame=0, atom_indices=backbone)
    return trajectory


def vmd_overlay_script(rgb, pdb_files, image_file, rotate_z=0, zoom=1.8, shadows=True):
    """Solid first structure with transparent overlays of the others."""
    red, green, blue = rgb
    load_lines = "\n".join(
        f"lappend molecules [mol new {{{path}}} type pdb waitfor all]" for path in pdb_files
    )
    return f'''
display projection Orthographic
display depthcue off
display shadows {'on' if shadows else 'off'}
display ambientocclusion on
display aoambient 0.8
display aodirect 0.4
axes location Off
color Display Background white
color change rgb {STATE_COLOR_ID} {red:.4f} {green:.4f} {blue:.4f}
material change opacity Transparent 0.25

set molecules {{}}
{load_lines}

foreach molecule $molecules {{
    mol bondsrecalc $molecule
    mol ssrecalc $molecule
    mol delrep 0 $molecule
    if {{$molecule == [lindex $molecules 0]}} {{
        mol representation NewCartoon 0.30 20 4.1
        mol color ColorID {STATE_COLOR_ID}
        mol material AOChalky
        mol selection all
        mol addrep $molecule
        mol representation Licorice 0.20 16 16
        mol color Name
        mol selection "not hydrogen"
        mol addrep $molecule
    }} else {{
        mol representation NewCartoon 0.22 16 4.1
        mol color ColorID {STATE_COLOR_ID}
        mol material Transparent
        mol selection all
        mol addrep $molecule
    }}
}}

display resetview
rotate z by {rotate_z}
scale by {zoom}
render TachyonInternal {{{image_file}}}
quit
'''.lstrip()


def crop_border(image, margin=20):
    """Crop white space, keeping a margin."""
    background = Image.new(image.mode, image.size, (255, 255, 255))
    box = ImageChops.difference(image, background).getbbox()
    if box is None:
        return image
    left, top, right, bottom = box
    return image.crop((
        max(left - margin, 0), max(top - margin, 0),
        min(right + margin, image.width), min(bottom + margin, image.height),
    ))


def vmd_executable():
    """VMD from VMD_EXECUTABLE, PATH, or ~/opt/vmd/bin/vmd."""
    executable = os.environ.get("VMD_EXECUTABLE") or shutil.which("vmd")
    local_vmd = Path.home() / "opt" / "vmd" / "bin" / "vmd"
    if executable is None and os.access(local_vmd, os.X_OK):
        executable = str(local_vmd)
    if executable is None:
        raise FileNotFoundError(
            "Install VMD to render the structures (https://www.ks.uiuc.edu/Research/vmd/), "
            "and put `vmd` on PATH or set VMD_EXECUTABLE."
        )
    return executable


def render_vmd(script_file, image_file, *, executable, size, cpu_threads, timeout):
    """Render one script with bounded CPU use and a saved log; return the cropped PNG path."""
    log_file = image_file.with_suffix(".vmd.log")
    env = os.environ.copy()
    env["VMDFORCECPUCOUNT"] = str(cpu_threads)
    print(f"Rendering {image_file.stem} with {cpu_threads} CPU threads; log: {log_file}", flush=True)
    image_file.unlink(missing_ok=True)
    started = time.monotonic()
    with log_file.open("w") as log:
        process = subprocess.Popen(
            # In text mode, set size here rather than using `display resize`.
            [executable, "-dispdev", "text",
             "-size", str(size[0]), str(size[1]), "-e", str(script_file)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
        )
        try:
            process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as error:
            process.kill()
            process.wait()  # Reap VMD so interruption leaves no running renderer.
            if isinstance(error, subprocess.TimeoutExpired):
                raise TimeoutError(f"VMD exceeded {timeout}s for {script_file.name}. See {log_file}.") from error
            raise
    if process.returncode != 0 or not image_file.exists():
        raise RuntimeError(
            f"VMD did not make an image for {script_file.name}; see {log_file}.\n"
            + "\n".join(log_file.read_text(errors="replace").splitlines()[-30:])
        )
    with Image.open(image_file) as rendered:
        image = crop_border(rendered.convert("RGB"))
    png_file = image_file.with_suffix(".png")
    image.save(png_file)
    image_file.unlink()
    print(f"Finished {png_file.name} in {time.monotonic() - started:.1f}s.", flush=True)
    return png_file


def render_cache_key(script_file, size):
    """Fingerprint the drawing commands, molecular coordinates, and image size."""
    digest = hashlib.sha256()
    digest.update(repr(tuple(size)).encode())
    # The script names its PDB files by absolute path; the key ignores the folder.
    digest.update(script_file.read_text().replace(str(script_file.parent), "").encode())
    for pdb_file in sorted(script_file.parent.glob(f"{script_file.stem}_sample*.pdb")):
        digest.update(pdb_file.read_bytes())
    return digest.hexdigest()


def render_groups(md_dir, output_dir, run_ids, xtc_frames, angles, atom_quads, *,
                  size, rotate_z, zoom, cpu_threads, timeout, shadows=True, force=False):
    """Write each group's PDBs and VMD script; render groups whose inputs changed.

    ``run_ids``, ``xtc_frames``, and ``angles`` have one row per group.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    topology = render_topology(md_dir / "structure.gro")
    colors = state_colors(len(run_ids))
    images = []
    for state in range(len(run_ids)):
        trajectory = aligned_group(md_dir, topology, run_ids[state], xtc_frames[state],
                                   angles[state], atom_quads)
        for stale in output_dir.glob(f"state{state}_sample*.pdb"):
            stale.unlink()  # A shorter group would otherwise leave old samples in the render key.
        pdb_files = []
        for sample, frame in enumerate(trajectory):
            pdb_file = output_dir / f"state{state}_sample{sample:02d}.pdb"
            frame.save_pdb(pdb_file)
            pdb_files.append(pdb_file)
        script_file = output_dir / f"state{state}.tcl"
        image_file = output_dir / f"state{state}.tga"
        # Rotate the horizontal N-to-C axis to vertical, N-terminus at the top.
        script_file.write_text(vmd_overlay_script(colors[state], pdb_files, image_file,
                                                  rotate_z=rotate_z, zoom=zoom, shadows=shadows))
        key_file = output_dir / f"state{state}.render.json"
        key = render_cache_key(script_file, size)
        png_file = image_file.with_suffix(".png")
        if (not force and png_file.exists() and key_file.exists()
                and json.loads(key_file.read_text())["key"] == key):
            print(f"Reusing {png_file.name}: rendering inputs unchanged.", flush=True)
        else:
            render_vmd(script_file, image_file, executable=vmd_executable(), size=size,
                       cpu_threads=cpu_threads, timeout=timeout)
            key_file.write_text(json.dumps({"key": key}) + "\n")
        images.append(png_file)
    return images
