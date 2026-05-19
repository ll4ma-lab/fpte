import torch

def compute_rotation_matrix_from_ortho6d(poses):
    B = poses.shape[0]
    if len(poses.shape) == 3:
        N = poses.shape[1]
    else:
        N = 1
    poses = poses.reshape(-1,6)
    assert poses.shape[-1] == 6
    x_raw = poses[:,0:3]#batch*3
    y_raw = poses[:,3:6]#batch*3

    x = torch.nn.functional.normalize(x_raw) #batch*3
    z = torch.cross(x,y_raw,dim=1) #batch*3
    z = torch.nn.functional.normalize(z)#batch*3
    y = torch.cross(z,x,dim=1)#batch*3

    x = x.reshape(B,N,3,1)
    y = y.reshape(B,N,3,1)
    z = z.reshape(B,N,3,1)
    matrix = torch.cat((x,y,z), -1) #batch,n,3,3

    # if N = 1, return (B,3,3)
    return matrix.squeeze()


