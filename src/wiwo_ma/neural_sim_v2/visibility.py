"""Optional compiled traversal, using exactly the existing static tree."""
from pathlib import Path
import ctypes as ct
import os
import subprocess

import numpy as np


NODE = np.dtype([("low",np.float64,(3,)),("high",np.float64,(3,)),
                 ("left",np.int32),("right",np.int32),("first",np.int32),("count",np.int32)],align=True)


def build_library(output):
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    source = Path(__file__).with_name("visibility.c")
    subprocess.run(["cc","-std=c11","-O3","-fPIC","-shared",str(source),"-lm","-o",str(output)],check=True)


class CompiledVisibility:
    def __init__(self,tree,library):
        self.triangles = np.ascontiguousarray(tree.triangles,dtype=np.float64)
        self.nodes = np.zeros(len(tree.nodes),dtype=NODE)
        index = []
        offset = 0
        for i,(low,high,triangles,children) in enumerate(tree.nodes):
            if triangles is None:
                left,right = children
                self.nodes[i] = (low,high,left,right,0,0)
            else:
                self.nodes[i] = (low,high,0,0,offset,len(triangles))
                index.append(triangles)
                offset += len(triangles)
        self.indices = np.concatenate(index).astype(np.int32) if index else np.empty(0,np.int32)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        binding = self.lib.nwif_segments
        binding.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,
                            ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        binding.restype = ct.c_int
        self.binding = binding

    def blocked(self,start,end):
        start = np.ascontiguousarray(start,dtype=np.float64)
        end = np.ascontiguousarray(end,dtype=np.float64)
        if start.shape!=end.shape or start.ndim!=2 or start.shape[1]!=3:
            raise ValueError("Use equally sized finite segment arrays with three coordinates")
        result = np.zeros(len(start),np.uint8)
        code = self.binding(self.nodes.ctypes.data,len(self.nodes),self.indices.ctypes.data,
                            self.triangles.ctypes.data,start.ctypes.data,end.ctypes.data,
                            len(start),result.ctypes.data)
        if code:
            raise RuntimeError("Visibility stack limit reached")
        return result.astype(bool)


def backend(tree):
    library = os.environ.get("WIWO_NWIF_VISIBILITY_LIBRARY")
    return CompiledVisibility(tree,library) if library else tree
