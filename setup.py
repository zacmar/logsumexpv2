from setuptools import setup
import os
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ['CC'] = 'g++-11'
os.environ['CXX'] = 'g++-11'
setup(
    name='logsumexpv2',
    packages=['logsumexpv2'],
    package_dir={'logsumexpv2': './logsumexpv2'},
    ext_package='logsumexpv2_cuda_ext',
    ext_modules=[
        CUDAExtension(
            'act',
            sources=['act.cpp', 'act_kernel.cu'],
            extra_compile_args={
                'cxx': ['-DGLOG_USE_GLOG_EXPORT'],
                'nvcc': ['-DGLOG_USE_GLOG_EXPORT']
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension},
)
