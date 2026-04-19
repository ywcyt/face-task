function T = affineTransformLeastSquares(x1, y1, x2, y2, x3, y3, x4, y4, x1_prime, y1_prime, x2_prime, y2_prime, x3_prime, y3_prime, x4_prime, y4_prime)
% 输入四对点 (x1, y1) 到 (x4, y4) 和目标坐标 (x1_prime, y1_prime) 到 (x4_prime, y4_prime)
% 构建超定方程组的矩阵 A 和 B； 
A = [x1, y1, 1, 0, 0, 0; 0, 0, 0, x1, y1, 1;x2, y2, 1, 0, 0, 0; 0, 0, 0, x2, y2, 1;x3, y3, 1, 0, 0, 0; 
0, 0, 0, x3, y3, 1;x4, y4, 1, 0, 0, 0; 0, 0, 0, x4, y4, 1];
B = [x1_prime;y1_prime;x2_prime;y2_prime;x3_prime;y3_prime;x4_prime;y4_prime;];
% 使用最小二乘法求解仿射变换矩阵的参数
params = A \ B; % 求解线性系统 A * params = B，这里MATLAB采用的就是最小二乘法进行求解
% 将结果整理成3x3仿射变换矩阵
T = [params(1), params(2), params(3);params(4), params(5), params(6);0, 0, 1];
end
