Header header
bool detected
float32 distance      # meters; -1.0 if not detected
float32 bearing       # degrees, Kairos convention: 0=behind, 90=right, 180=front, 270=left
float32 confidence    # fraction of the frame occupied by the person mask (rough proxy, not calibrated)
string source          # 'depth', 'lidar', 'depth+lidar', or 'none'
