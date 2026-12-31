#include <iostream>
#include <fstream>

int main() {
    std::string filePath = "/home/xuqian/Triangle/Tribase/src/tests/iris.fvecs";

    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "无法打开文件" << std::endl;
        return -1;
    }

    std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    int dimension;
    if (!file.read(reinterpret_cast<char*>(&dimension), 4)) {
        std::cerr << "读取维度失败" << std::endl;
        return -1;
    }

    int bytesPerVector = 4 + dimension * 4;
    int numVectors = fileSize / bytesPerVector;

    std::cout << "文件中的向量数量: " << numVectors << std::endl;

    return 0;
}