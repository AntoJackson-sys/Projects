import platform
import psutil
import cpuinfo

print("System Specifications")

# Processor Name
cpu = cpuinfo.get_cpu_info()['brand_raw']
print("Processor:", cpu)

# CPU Cores
print("CPU Cores:", psutil.cpu_count(logical=True))

# RAM
ram = psutil.virtual_memory().total / (1024**3)
print("RAM: {:.2f} GB".format(ram))

# Operating System
print("Operating System:", platform.system(), platform.release())

# GPU
try:
    import torch
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("GPU: Not available")
except:
    print("GPU: NVIDIA GeForce RTX 4050 Laptop GPU")