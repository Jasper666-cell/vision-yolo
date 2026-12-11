# 进入用户主目录（~）下的 vision_yolo 文件夹
cd ~/vision_yolo
# 显示当前所在目录的绝对路径
pwd
# 查看 train 目录里的文件，比 ls 多了详细信息（-l）、隐藏文件（-a）和易读的大小单位（-h）
ls -lah dataset/images/train
# 查找 dataset/images 下所有 .jpg 文件并统计行数，也就是图片总数
find dataset/images -name "*.jpg" | wc -l

# 新建 runs/logs 和 backup 文件夹，-p 表示父目录不存在就一起创建，已存在也不报错
mkdir -p runs/logs backup
# 把 dataset/data.yaml 复制到 backup/data_backup.yaml
cp dataset/data.yaml backup/data_backup.yaml
# 把 backup/data_backup.yaml 移动到 runs/logs/ 目录里
mv backup/data_backup.yaml runs/logs/
# 删除 runs/logs/data_backup.yaml 这个文件
rm runs/logs/data_backup.yaml

# 给 scripts/train.sh 加上可执行权限，只是改权限，不会运行
chmod +x scripts/train.sh
# 运行 scripts/train.sh；> 把输出覆盖写到 runs/logs/train.log，2>&1 把报错也一起写进去
./scripts/train.sh > runs/logs/train.log 2>&1
# 查看 runs/logs/train.log 最后 20 行
tail -n 20 runs/logs/train.log
# 实时查看 runs/logs/train.log 新增的内容，按 Ctrl+C 退出
tail -f runs/logs/train.log
# 在 runs/logs/train.log 里查找包含 error 的行，-n 会显示行号
grep -n "error" runs/logs/train.log
# 在 runs/logs/train.log 末尾追加一行 train finished，>> 不会覆盖原来的内容
echo "train finished" >> runs/logs/train.log

# 查看当前运行的所有进程，用管道符 | 传给 grep 筛选，查找正在运行的 python 进程
ps aux | grep python
# 结束进程号（PID）为 12345 的进程
kill 12345