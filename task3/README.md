# Partial fixing of shadows
Fixes inconsistent triangle orientations in an OFF mesh and aligns normals outward.  

**Input:** inp.off — triangle mesh file (initially gotten from task2)  
**Output:** res.off — same mesh with fixed orientation

**Run:**
    python shadows.py

Program unfortunately doesn't fix all the shadows, I don't know how to manage to fix all of them. My algo uses a manifold graph representation of our surface and propagate the "right" orientation through all components. 