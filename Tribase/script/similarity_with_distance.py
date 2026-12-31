import sys

def parse_line(line):
    elements = line.strip().split()
    return [(int(elements[i]), float(elements[i + 1])) for i in range(0, len(elements), 2)]


def calculate_similarity(line1, line2):
    list1 = parse_line(line1)
    list2 = parse_line(line2)
    match_count = 0

    dist2_max = max(dist for _, dist in list2) if list2 else float('0')
    epsilon = sys.float_info.epsilon

    ids2 = set(id for id, _ in list2)

    for id1, dist1 in list1:
        if id1 in ids2 or dist1 <= dist2_max or abs(dist1 - dist2_max) <= epsilon:
            match_count += 1

    return match_count / len(list1) if list1 else 0




def main(file1_path, file2_path):
    with open(file1_path, 'r') as f1, open(file2_path, 'r') as f2:
        total_similarity = 0
        line_count = 0
        total_count = 0

        for line1, line2 in zip(f1, f2):
            list1 = parse_line(line1)
            list2 = parse_line(line2)
            total_similarity += calculate_similarity(line1, line2)
            line_count += 1
            total_count += len(list1)

        avg_similarity = total_similarity / line_count if line_count else 0
        return avg_similarity, total_count

if __name__ == '__main__':
    

    file1_path = '/home/xuqian/Triangle/Tribase/results/results.txt'
    file2_path = '/home/xuqian/Triangle/benchmarks/sift1m/result/groundtruth_100.txt'

    avg_similarity, total_count = main(file1_path, file2_path)
    print(f"平均相似度: {avg_similarity * 100:.4f}%")
    print(f"总数: {total_count}")
