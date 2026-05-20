"""
Programming Assignment 3
Submission Functions
"""

import numpy as np
import scipy

import helper


"""
Q2.1 Eight Point Algorithm
   [I] pts1 -- points in image 1 (Nx2 matrix)
       pts2 -- points in image 2 (Nx2 matrix)
   [O] F -- the fundamental matrix (3x3 matrix)
"""
def eight_point(pts1, pts2):
    # Normalize the points
    pts1, T1 = helper.normalize_points(pts1)
    pts2, T2 = helper.normalize_points(pts2)

    x1, y1 = pts1[:, 0], pts1[:, 1]
    x2, y2 = pts2[:, 0], pts2[:, 1]

    A = np.column_stack([
        x2*x1, x2*y1, x2,
        y2*x1, y2*y1, y2,
        x1,    y1,    np.ones(len(x1))
    ])
    
    # Calculate F using SVD
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # Enforce rank-2 constraint
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0
    F = U @ np.diag(S) @ Vt

    # Refine the solution by using local minimization
    F = helper.refineF(F, pts1, pts2)

    # Un-normalize F
    F = T2.T @ F @ T1

    # Replace pass with output
    return F


"""
Q2.2 Epipolar Correspondences
   [I] im1 -- image 1 (H1xW1 matrix)
       im2 -- image 2 (H2xW2 matrix)
       F -- fundamental matrix from image 1 to image 2 (3x3 matrix)
       pts1 -- points in image 1 (Nx2 matrix)
   [O] pts2 -- points in image 2 (Nx2 matrix)
"""
def epipolar_correspondences(im1, im2, F, pts1):

    # Note: pts1 is in heterogeneous coordinate system
    #   Converts pts1 to homogeneous coordinate system

    # Note: epipolar lines (ax + by + c = 0)

    # Calculate candidate corresponding points along epipolar line in im2

    # Create image patch(es)
    # Remember to pad your image to get your patches.
    # This is a nifty function to create multiple patches in one line:
    #   np.lib.stride_tricks.sliding_window_view(padded_im, window_shape=(width, width), axis=(0, 1))

    # Calculate similarity (or difference) between patch in im1 and candidate patches in im2

    # Select the best correspondence match for each point in pts1

    # Replace pass with output
    #------
    w = 7  #half-window size (full window = 2w+1 = 15)
    H, W = im2.shape[:2]

    #Pad both images to handle border points
    pad = w
    im1_pad = np.pad(im1, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
    im2_pad = np.pad(im2, ((pad, pad), (pad, pad), (0, 0)), mode='edge')

    pts2 = []

    for pt in pts1:
        x1, y1 = pt[0], pt[1]

        #Convert to homogeneous and compute epipolar line
        x1_h = np.array([x1, y1, 1.0])
        l = F @ x1_h          # [a, b, c] such that ax + by + c = 0
        a, b, c = l

        #Extract patch around the point in im1
        r1 = int(round(y1)) + pad
        c1 = int(round(x1)) + pad
        patch1 = im1_pad[r1 - w: r1 + w + 1, c1 - w: c1 + w + 1].astype(np.float64)

        best_score = np.inf
        best_pt = (x1, y1)

        #Search candidate and Iterate
        for x2 in range(w, W - w):
            if abs(b) > 1e-8:
                y2 = -(a * x2 + c) / b
            else:
                #Nearly vertical line, iterate over y instead
                continue

            y2 = int(round(y2))
            if y2 < w or y2 >= H - w:
                continue

            #Extract patch in im2 (using padded image)
            r2 = y2 + pad
            c2 = x2 + pad
            patch2 = im2_pad[r2 - w: r2 + w + 1, c2 - w: c2 + w + 1].astype(np.float64)

            #Squared Euclidean distance between patches
            score = np.sum((patch1 - patch2) ** 2)

            if score < best_score:
                best_score = score
                best_pt = (x2, y2)

        pts2.append(best_pt)

    return np.array(pts2)


"""
Q2.3 Essential Matrix
   [I] F -- the fundamental matrix (3x3 matrix)
       K1 -- camera matrix 1 (3x3 matrix)
       K2 -- camera matrix 2 (3x3 matrix)
   [O] E -- the essential matrix (3x3 matrix)
"""
def essential_matrix(F, K1, K2):
    # Replace pass with your implementation
    return K2.T @ F @ K1


"""
Q2.4 Triangulation
   [I] P1 -- camera projection matrix 1 (3x4 matrix)
       pts1 -- points in image 1 (Nx2 matrix)
       P2 -- camera projection matrix 2 (3x4 matrix)
       pts2 -- points in image 2 (Nx2 matrix)
   [O] pts3d -- 3D points in space (Nx3 matrix)
"""
def triangulate(P1, pts1, P2, pts2):
    # replace pass with your implementation
    pts3d = []

    for (x1, y1), (x2, y2) in zip(pts1, pts2):

        A = np.array([
            y1 * P1[2] - P1[1],
            P1[0] - x1 * P1[2],
            y2 * P2[2] - P2[1],
            P2[0] - x2 * P2[2],
        ])

        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]

        #Convert from homogeneous to 3D
        pts3d.append(X[:3] / X[3])

    return np.array(pts3d)


"""
Q3.1 Image Rectification
   [I] K1 K2 -- camera matrices (3x3 matrix)
       R1 R2 -- rotation matrices (3x3 matrix)
       t1 t2 -- translation vectors (3x1 matrix)
   [O] M1 M2 -- rectification matrices (3x3 matrix)
       K1p K2p -- rectified camera matrices (3x3 matrix)
       R1p R2p -- rectified rotation matrices (3x3 matrix)
       t1p t2p -- rectified translation vectors (3x1 matrix)
"""
def rectify_pair(K1, K2, R1, R2, t1, t2):
    # Compute the optical centers of each camera
    c1 = -np.linalg.inv(R1) @ t1
    c2 = -np.linalg.inv(R2) @ t2

    # Compute T = (c1 - c2) / norm(c1 - c2)
    

    # Compute the rotation matrix R_tilde and set R1p and R2p equal to R_tilde
    r1 = (c1 - c2) / np.linalg.norm(c1 - c2)

    r2 = np.cross(R1[2, :], r1.ravel())
    r2 = r2 / np.linalg.norm(r2)
    r2 = r2.reshape(-1, 1)

    r3 = np.cross(r2.ravel(), r1.ravel())
    r3 = r3.reshape(-1, 1)

    R_tilde = np.hstack((r1, r2, r3)).T
    R1p = R_tilde
    R2p = R_tilde

    # Compute the new intrinsic parameters as K1p = K2p = K2
    K1p = K2.copy()
    K2p = K2.copy()

    # Compute the new translation vectors t1p and t2p
    t1p = -R_tilde @ c1
    t2p = -R_tilde @ c2

    # Compute the rectification matrices M1 and M2
    M1 = (K1p @ R1p) @ np.linalg.inv(K1 @ R1)
    M2 = (K2p @ R2p) @ np.linalg.inv(K2 @ R2)

    # replace pass with output
    return M1, M2, K1p, K2p, R1p, R2p, t1p, t2p


"""
Q3.2 Disparity Map
   [I] im1 -- image 1 (H1xW1 matrix)
       im2 -- image 2 (H2xW2 matrix)
       max_disp -- scalar maximum disparity value
       win_size -- scalar window size value
   [O] dispM -- disparity map (H1xW1 matrix)
"""
def get_disparity(im1, im2, max_disp, win_size):
    # kernel = np.ones((win_size, win_size), dtype=np.float32)
    kernel = np.ones((win_size, win_size), dtype=np.float32)
    dispM = np.zeros(im1.shape, dtype=np.uint16)

    best_dist = np.full(im1.shape, np.inf, dtype=np.float32)
    for d in range(max_disp + 1):
        #Shift im2 to the right by d pixels to align with im1
        im2_shifted = np.roll(im2, d, axis=1)

        #Compute squared difference at every pixel
        diff = (im1 - im2_shifted) ** 2
        
        dist = scipy.signal.convolve2d(diff, kernel, mode="same", boundary="symm")

        better = dist < best_dist
        best_dist[better] = dist[better]
        dispM[better] = d

    # replace pass by your implementation
    return dispM


"""
Q3.3 Depth Map
   [I] dispM -- disparity map (H1xW1 matrix)
       K1 K2 -- camera matrices (3x3 matrix)
       R1 R2 -- rotation matrices (3x3 matrix)
       t1 t2 -- translation vectors (3x1 matrix)
   [O] depthM -- depth map (H1xW1 matrix)
"""
def get_depth(dispM, K1, K2, R1, R2, t1, t2):
    # replace pass by your implementation
    #Compute optical centers
    c1 = -np.linalg.inv(R1) @ t1
    c2 = -np.linalg.inv(R2) @ t2

    #Baseline
    b = np.linalg.norm(c1 - c2)

    #Focal length
    f = K1[0, 0]

    #Avoid division by zero: set depth to 0 where disparity is 0
    depthM = np.zeros(dispM.shape, dtype=np.float32)
    mask = dispM > 0
    depthM[mask] = (b * f) / dispM[mask]

    return depthM


"""
Q4.1 Camera Matrix Estimation
   [I] x -- 2D points (Nx2 matrix)
       X -- 3D points (Nx3 matrix)
   [O] P -- camera matrix (3x4 matrix)
"""
def estimate_pose(x, X):
    # replace pass by your implementation
    pass


"""
Q4.2 Camera Parameter Estimation
   [I] P -- camera matrix (3x4 matrix)
   [O] K -- camera intrinsics (3x3 matrix)
       R -- camera extrinsics rotation (3x3 matrix)
       t -- camera extrinsics translation (3x1 matrix)
"""
def estimate_params(P):
    # Compute SVD on P to recover camera center class c
    #   Note: the output for c is in homogeneous coordinate system;
    #           convert to heterogeneous coordinate system.

    # Extract M matrix (KR) from P matrix

    # Run RQ decomposition on M
    K, R = scipy.linalg.rq(M)

    # The RQ decomposition solution is not unique, so we need to make the
    #   diagonal of K and the determinant of R positive.
    for i in range(3):
        if K[i, i] < 0:
            K[:, i] *= -1
            R[i, :] *= -1
    if np.linalg.det(R) < 0:
        R = -R

    # Compute the translation t = -Rc

    # replace pass with your output
    pass
