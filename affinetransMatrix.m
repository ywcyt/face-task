function res=affinetransMatrix(x1,y1,x2,y2,x3,y3,x_prime1,y_prime1,x_prime2,y_prime2,x_prime3,y_prime3)   % 计算仿射变换矩阵的函数
A=[x1,y1,1;x2,y2,1;x3,y3,1]; % 输入点矩阵
B1=[x_prime1;x_prime2;x_prime3]; % 输出点矩阵的x和y
B2=[y_prime1;y_prime2;y_prime3]; % 输出点矩阵的x和y
% 计算a11, a12, tx和a21, a22, ty
T1=A \ B1; % 求解 [a11; a12; tx]
T2=A \ B2; % 求解 [a21; a22; ty]
% 构造仿射变换矩阵
T=[T1(1),T1(2),T1(3);T2(1),T2(2),T2(3);0, 0, 1];
res=T; 
end
