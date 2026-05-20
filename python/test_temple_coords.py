import cv2
import numpy as np
import helper as hlp
import skimage.io as io
import submission as sub
import matplotlib.pyplot as plt

"""
Part 1 (Q2): Sparse Reconstruction
"""


def main():

    # 1. Load the two temple images and the points from data/some_corresp.npz

    im1 = cv2.imread("../data/im1.png")
    im2 = cv2.imread("../data/im2.png")
    corresp = np.load("../data/some_corresp.npz")

    # OpenCV uses BGR, while matplotlib uses RGB
    im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB)
    im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2RGB)

    pts1_corresp = corresp["pts1"]
    pts2_corresp = corresp["pts2"]

    # 2. Run eight_point to compute F
    F = sub.eight_point(pts1_corresp, pts2_corresp)
    # This is used for visualization and debugging of the eight point algorithm
    #hlp.displayEpipolarF(im1, im2, F)
    #print("Fundamental Matrix F: ")
    #print(F)

    # 3. Load points in image 1 from data/temple_coords.npz

    pts1 = np.load("../data/temple_coords.npz")["pts1"]

    # 4. Run epipolar_correspondences to get points in image 2
    pts2 = sub.epipolar_correspondences(im1, im2, F, pts1)
    # This is used for visualization and debugging the epipolar correspondences
    #hlp.epipolarMatchGUI(im1, im2, F)

    # 5. Load intrinsics and compute the camera projection matrix P1

    intrinsics = np.load("../data/intrinsics.npz")
    K1 = intrinsics["K1"]
    K2 = intrinsics["K2"]

    R1 = np.eye(3)
    t1 = np.zeros((3, 1))
    P1 = intrinsics["K1"] @ np.hstack((R1, t1))

    # 6. Compute essential matrix
    E = sub.essential_matrix(F, K1, K2)
    print("Essential Matrix E: ")
    print(E)
    # 7. Use camera 2 to get 4 camera projection matrices P2

    M2_candidates = hlp.camera2(E)

    # 8. Run triangulate using the projection matrices

    # 9. Figure out the correct M2 and 3D pts (pts3d) and calculate P2

    best_P2 = None
    best_pts3d = None
    max_positive = -1

    for i in range(4):
        M2 = M2_candidates[:, :, i]
        P2 = K2 @ M2

        pts3d = sub.triangulate(P1, pts1, P2, pts2)

        pts3d_h = np.hstack((pts3d, np.ones((pts3d.shape[0], 1))))
        cam2_pts = (M2 @ pts3d_h.T).T

        positive = np.sum((pts3d[:, 2] > 0) & (cam2_pts[:, 2] > 0))

        if positive > max_positive:
            max_positive = positive
            best_P2 = P2
            best_pts3d = pts3d
            best_M2 = M2

    P2 = best_P2
    pts3d = best_pts3d

    # 10. Compute the reprojection_error of the 3D points
    
    print("P1 reprojection error:", hlp.reprojection_error(pts3d, pts1, P1))
    print("P2 reprojection error:", hlp.reprojection_error(pts3d, pts2, P2))

    # 11. Scatter plot the correct 3D points
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.scatter(pts3d[:, 0], pts3d[:, 2], -pts3d[:, 1])
    #ax.axis("equal")
    #ax.set_aspect('equal', adjustable='box')
    #ax.set_box_aspect([1,1,1])
    ax.set_xlim(-1, 1)
    ax.set_ylim( 3, 5)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    plt.tight_layout()
    plt.show()

    # 12. Save the computed extrinsic parameters (R1,R2,t1,t2) to data/extrinsics.npz
    R2_t2 = np.linalg.inv(K2) @ P2
    R2 = R2_t2[:, :3]
    t2 = R2_t2[:, 3, np.newaxis]
    np.savez("../data/extrinsics.npz", R1=R1, t1=t1, R2=R2, t2=t2)


if __name__ == "__main__":
    main()
