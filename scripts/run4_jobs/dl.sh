source /workspace/env.sh
HF_XET_HIGH_PERFORMANCE=1 hf download allenai/Olmo-3-7B-Instruct > /workspace/logs/dl7.log 2>&1
echo DL7 DONE >> /workspace/logs/dl7.log
HF_HOME=/dev/shm/hf HF_XET_HIGH_PERFORMANCE=1 hf download allenai/Olmo-3.1-32B-Instruct > /workspace/logs/dl32.log 2>&1
echo DL32 DONE >> /workspace/logs/dl32.log
