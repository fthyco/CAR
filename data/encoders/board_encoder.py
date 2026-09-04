import struct
import numpy as np
import torch  
import fast_core


_ENV = fast_core.ChessEnv()


def encode_fen(fen: str) -> bytes:
    """
    Encode a FEN string into a packed binary blob of 1152 float32 values (18*8*8).
    Returns raw bytes suitable for storing in a parquet `binary` column.
    Raises ValueError if the FEN is malformed and fast_core rejects it.
    """
    env_state = fast_core.EnvironmentState()
    env_state.pieces = fast_core.Pieces.load_from_fen(fen)
    env_state.state = fast_core.GameState.load_from_fen(fen)

    flat = _ENV.get_encoded_state(env_state)   
    return np.array(flat, dtype=np.float32).tobytes()


def encode_fen_tensor(fen: str) -> "torch.Tensor":
    """
    Convenience wrapper that returns a (18, 8, 8) float32 PyTorch tensor.
    Useful for inference / debugging.
    """
    flat_bytes = encode_fen(fen)
    flat = struct.unpack("1152f", flat_bytes)
    return torch.tensor(flat, dtype=torch.float32).view(18, 8, 8)
