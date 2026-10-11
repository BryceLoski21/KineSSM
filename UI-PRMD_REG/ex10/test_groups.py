
# 测试分组索引
groups = {
    'head': [0, 1, 2],
    'torso': [3, 4, 5, 6, 7, 8],
    'left_arm': [9, 10, 11, 12, 13, 14, 15, 16],
    'right_arm': [17, 18, 19, 20, 21, 22, 23, 24],
    'left_leg': [25, 26, 27, 28, 29, 30, 31],
    'right_leg': [32, 33, 34, 35, 36, 37, 38]
}

all_indices = []
for group_name, indices in groups.items():
    all_indices.extend(indices)

print(f"所有索引: {sorted(all_indices)}")
print(f"预期范围: {list(range(39))}")
print(f"长度: {len(all_indices)}")
print(f"断言结果: {sorted(all_indices) == list(range(39))}")

# 检查是否有重复
seen = set()
duplicates = []
for idx in all_indices:
    if idx in seen:
        duplicates.append(idx)
    seen.add(idx)

if duplicates:
    print(f"重复的索引: {duplicates}")
else:
    print("无重复索引")
