import torch


def transfer_weights(baseline_path, fdd_model):

    old = torch.load(baseline_path, map_location="cpu", weights_only=True)

    new = fdd_model.state_dict()

    copied = 0

    for old_k, v in old.items():

        new_k = None

        # =========================
        # Encoder
        # =========================

        if old_k.startswith("e1."):

            new_k = "spatial.e1." + old_k[3:]

        elif old_k.startswith("e2."):

            new_k = "spatial.e2." + old_k[3:]

        elif old_k.startswith("e3."):

            new_k = "spatial.e3." + old_k[3:]

        # =========================
        # Decoder
        # =========================

        elif old_k.startswith("d3."):

            new_k = "decoder.d3." + old_k[3:]

        elif old_k.startswith("d2."):

            new_k = "decoder.d2." + old_k[3:]

        elif old_k.startswith("d1."):

            new_k = "decoder.d1." + old_k[3:]

        elif old_k.startswith("out."):

            new_k = "decoder.out." + old_k[4:]

        # =========================
        # Bottleneck
        # =========================

        elif old_k.startswith("mid."):

            new_k = "mid.mid." + old_k[4:]

        if new_k is not None:

            if new_k in new:

                if v.shape == new[new_k].shape:

                    new[new_k] = v

                    copied += 1

                    print("COPY:", old_k, "->", new_k)

                else:

                    print("Shape mismatch:", old_k, v.shape, new[new_k].shape)

            else:

                print("Not found:", new_k)

    print("迁移数量:", copied)

    fdd_model.load_state_dict(new)

    return fdd_model
