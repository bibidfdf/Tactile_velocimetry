import torch
import numpy as np

def collate_events_to_xyptb(batch):
    """
    batch: list of (ev4, y) where
      ev4: (N,4) float tensor [x,y,t,p]
      y:   (2,) float tensor [d,v]
    returns:
      events5: (N_total,5) float tensor [x,y,t,p,b]
      Y:       (B,2) float tensor
    """
    ev_list, y_list = zip(*batch)
    B = len(ev_list)

    events5_list = []
    for bi, ev4 in enumerate(ev_list):
        if ev4.numel() == 0:
          # # dummy event: x=0, y=0, t=0, p=-1
          # ev4 = torch.tensor([[0.0, 0.0, 1.0, -1.0]], dtype=torch.float32)

          # dummy event with invalid coords -> ignored by histogram layer
          ev4 = torch.tensor([[-1.0, -1.0, 0.0, -1.0]], dtype=torch.float32)

        bcol = torch.full((ev4.shape[0], 1), float(bi), dtype=torch.float32)
        ev5 = torch.cat([ev4, bcol], dim=1) # (N, 5)
        events5_list.append(ev5)

    events5 = torch.cat(events5_list, dim=0)
    Y = torch.stack(y_list, dim=0)
    return events5, Y

def make_collate_event_windows_to_xyptb_v(T=5):
    T = int(T)

    def collate_event_windows_to_xyptb(batch):
        seq_list, y_list = zip(*batch)
        B = len(seq_list)

        events5_list = []

        for bi, seq in enumerate(seq_list):
            sample_has_events = False

            for ti, ev4 in enumerate(seq):
                if ev4.numel() == 0:
                    continue
                
                ev = ev4.clone()  # (N,4) [x,y,t,p]
                # map local 1ms time to global 5ms window time
                ev[:, 2] = (ti + ev[:, 2].clamp(0.0, 1.0)) / float(T)

                bcol = torch.full((ev.shape[0], 1), float(bi), dtype=torch.float32)
                ev5 = torch.cat([ev, bcol], dim=1)  # (N,5) [x,y,t,p,b]
                events5_list.append(ev5)
                sample_has_events = True

            # if all 5 slices are empty, add one invalid dummy event
            if not sample_has_events:
                events5_list.append(
                    torch.tensor([[-1.0, -1.0, 0.0, -1.0, float(bi)]], dtype=torch.float32)
                )

        events5 = torch.cat(events5_list, dim=0)
        Y = torch.stack(y_list, dim=0)   # (B,1)
        return events5, Y
    
    return collate_event_windows_to_xyptb


def make_collate_event_windows_to_xyptb_joint_vd(T=5):
    T = int(T)

    def collate_event_windows_to_xyptb_joint(batch):
        """
        Input batch item:
            seq: list of T tensors, each (N_i,4) [x,y,t,p]
            y_depth: (T,)
            y_vel: (1,)
        Output:
            events5: (N_total,5) [x,y,t_global,p,b]
            Yd: (B,T)
            Yv: (B,1)
        """
        seq_list, yd_list, yv_list = zip(*batch)
        B = len(seq_list)

        events5_list = []

        for bi, seq in enumerate(seq_list):
            sample_has_events = False

            for ti, ev4 in enumerate(seq):
                if ev4.numel() == 0:
                    continue

                ev = ev4.clone()  # (N,4)
                # map local [0,1] time in each 1ms slice to global [0,1] over the whole T-slice window
                ev[:, 2] = (ti + ev[:, 2].clamp(0.0, 1.0)) / float(T)

                bcol = torch.full((ev.shape[0], 1), float(bi), dtype=torch.float32)
                ev5 = torch.cat([ev, bcol], dim=1)  # (N,5) [x,y,t,p,b]
                events5_list.append(ev5)
                sample_has_events = True

            # if all slices are empty, add one invalid dummy event
            if not sample_has_events:
                events5_list.append(
                    torch.tensor([[-1.0, -1.0, 0.0, -1.0, float(bi)]], dtype=torch.float32)
                )

        
        events5 = torch.cat(events5_list, dim=0)
        Yd = torch.stack(yd_list, dim=0)   # (B,T)
        Yv = torch.stack(yv_list, dim=0)   # (B,1)
        return events5, Yd, Yv
    
    return collate_event_windows_to_xyptb_joint


def make_collate_event_windows_to_step_xyptb_joint(T=5):
    T = int(T)

    def collate_fn(batch):
        """
        batch item:
            seq: list of T tensors, each (N_i,4) [x,y,t,p]
            y_depth: (T,)
            y_vel: (1,)

        returns:
            seq_events5: list length T, each (N_t,5) [x,y,t,p,b]
            Yd: (B,T)
            Yv: (B,1)
        """
        seq_list, yd_list, yv_list = zip(*batch)
        B = len(seq_list)

        step_events = [[] for _ in range(T)]

        for bi, seq in enumerate(seq_list):
            for ti in range(T):
                ev4 = seq[ti]

                if ev4.numel() == 0:
                    # dummy invalid event to preserve batch indexing at this timestep
                    ev5 = torch.tensor([[-1.0, -1.0, 0.0, -1.0, float(bi)]], dtype=torch.float32)
                else:
                    bcol = torch.full((ev4.shape[0], 1), float(bi), dtype=torch.float32)
                    ev5 = torch.cat([ev4, bcol], dim=1)  # (N,5)

                step_events[ti].append(ev5)

        seq_events5 = [torch.cat(step_events[ti], dim=0) for ti in range(T)]
        Yd = torch.stack(yd_list, dim=0)   # (B,T)
        Yv = torch.stack(yv_list, dim=0)   # (B,1)
        return seq_events5, Yd, Yv

    return collate_fn


def make_collate_event_windows_to_step_xyptb_joint_with_count0(T=5):
    T = int(T)

    def collate_fn(batch):
        """
        batch item:
            seq: list of T tensors, each (N_i,4) [x,y,t,p]
            y_depth: (T,)
            y_vel: (1,)
            count0: (1,)

        returns:
            seq_events5: list length T, each (N_t,5)
            Yd: (B,T)
            Yv: (B,1)
            count0: (B,1)
        """
        seq_list, yd_list, yv_list, c0_list = zip(*batch)
        B = len(seq_list)

        step_events = [[] for _ in range(T)]

        for bi, seq in enumerate(seq_list):
            for ti in range(T):
                ev4 = seq[ti]

                if ev4.numel() == 0:
                    ev5 = torch.tensor(
                        [[-1.0, -1.0, 0.0, -1.0, float(bi)]],
                        dtype=torch.float32
                    )
                else:
                    bcol = torch.full((ev4.shape[0], 1), float(bi), dtype=torch.float32)
                    ev5 = torch.cat([ev4, bcol], dim=1)

                step_events[ti].append(ev5)

        seq_events5 = [torch.cat(step_events[ti], dim=0) for ti in range(T)]

        Yd = torch.stack(yd_list, dim=0)
        Yv = torch.stack(yv_list, dim=0)
        count0 = torch.stack(c0_list, dim=0)  # (B,1)

        return seq_events5, Yd, Yv, count0

    return collate_fn