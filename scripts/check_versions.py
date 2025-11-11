import sys
import platform

print("="*60)
print("Version Compatibility Check")
print("="*60)

print("\n1. Python Version:")
print(f"   Version: {sys.version}")
print(f"   Executable: {sys.executable}")
python_version = sys.version_info
print(f"   Major.Minor: {python_version.major}.{python_version.minor}.{python_version.micro}")

print("\n2. Operating System:")
print(f"   System: {platform.system()}")
print(f"   Release: {platform.release()}")
print(f"   Architecture: {platform.machine()}")

print("\n3. Installed Packages:")
packages_to_check = [
    'torch', 'flwr', 'ray', 'numpy', 'pandas', 
    'sklearn', 'matplotlib', 'seaborn', 'pyyaml'
]

for package in packages_to_check:
    try:
        if package == 'sklearn':
            import sklearn
            print(f"   {package:15s}: {sklearn.__version__}")
        elif package == 'pyyaml':
            import yaml
            print(f"   {package:15s}: {yaml.__version__}")
        else:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'unknown')
            print(f"   {package:15s}: {version}")
    except ImportError:
        print(f"   {package:15s}: NOT INSTALLED")

print("\n4. PyTorch Details:")
try:
    import torch
    print(f"   Version: {torch.__version__}")
    print(f"   CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   cuDNN Version: {torch.backends.cudnn.version()}")
    else:
        print(f"   CUDA Available: False (CPU-only)")
    
    print(f"   Backend: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
except ImportError:
    print("   PyTorch: NOT INSTALLED")

print("\n5. Ray Details:")
try:
    import ray
    print(f"   Version: {ray.__version__}")
    print(f"   Ray initialized: {ray.is_initialized()}")
except ImportError:
    print("   Ray: NOT INSTALLED")
except Exception as e:
    print(f"   Ray: Error checking - {e}")

print("\n6. Flower Details:")
try:
    import flwr as fl
    print(f"   Version: {fl.__version__}")
except ImportError:
    print("   Flower: NOT INSTALLED")
except Exception as e:
    print(f"   Flower: Error checking - {e}")

print("\n7. Compatibility Check:")
print("\n   Known Compatibility Issues:")

python_version_tuple = (python_version.major, python_version.minor)
if python_version_tuple >= (3, 13):
    print("   ⚠️  Python 3.13+ may have issues with Ray")
    print("      Recommendation: Use Python 3.10 or 3.11")

try:
    import torch
    if torch.cuda.is_available():
        print("   ⚠️  CUDA-enabled PyTorch can cause DLL issues on Windows")
        print("      Recommendation: Try CPU-only PyTorch if Ray fails")
except:
    pass

try:
    import ray
    ray_version = ray.__version__
    major, minor = map(int, ray_version.split('.')[:2])
    if major < 2:
        print("   ⚠️  Ray < 2.0 may have Windows compatibility issues")
        print("      Recommendation: Use Ray >= 2.0")
except:
    pass

print("\n8. Visual C++ Redistributable Check:")
try:
    import ctypes
    import os
    
    vc_redist_paths = [
        r"C:\Windows\System32\vcruntime140.dll",
        r"C:\Windows\System32\msvcp140.dll",
        r"C:\Windows\System32\vcruntime140_1.dll",
    ]
    
    found_dlls = []
    for dll_path in vc_redist_paths:
        if os.path.exists(dll_path):
            found_dlls.append(os.path.basename(dll_path))
    
    if found_dlls:
        print(f"   Found DLLs: {', '.join(found_dlls)}")
    else:
        print("   ⚠️  Visual C++ Redistributable DLLs not found in System32")
        print("      This may cause PyTorch DLL loading issues")
except Exception as e:
    print(f"   Could not check: {e}")

print("\n9. Recommendations:")
print("\n   If Ray fails with DLL errors:")
print("   1. Install Visual C++ Redistributable (x64):")
print("      https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist")
print("   2. Try CPU-only PyTorch:")
print("      pip uninstall torch")
print("      pip install torch --index-url https://download.pytorch.org/whl/cpu")
print("   3. Use the simple version (no Ray):")
print("      python scripts/run_federated_simple.py")
print("   4. Consider WSL2 for better Ray support")

print("\n" + "="*60)

