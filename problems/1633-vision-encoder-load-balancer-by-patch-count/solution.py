import heapq

def route_images(images, gpus_per_machine, patch_size):
    """Route each image to the least-loaded GPU (by patches) on its machine; return assignments and final loads."""
    n_machines = max((image["machine"] for image in images), default=-1) + 1

    assignments = []
    loads = [[0] * gpus_per_machine for _ in range(n_machines)]

    heaps = [
        [(0, gpu) for gpu in range(gpus_per_machine)]
        for _ in range(n_machines)
    ]

    for image in images:
        patches = (image["width"] // patch_size) *(image["height"] // patch_size)

        load, gpu = heapq.heappop(heaps[image["machine"]])
        assigned = (image["machine"], gpu, patches)
        heapq.heappush(heaps[image["machine"]], (load + patches, gpu))
        assignments.append(assigned)
        loads[image["machine"]][gpu] = patches + load

    return {
        "assignment": assignments,
        "loads": loads,
    }


