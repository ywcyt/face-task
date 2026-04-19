function registeredImage = applyAffineTransform(distortedImage, T, outputSize)
%APPLYAFFINETRANSFORM Apply affine transform with inverse mapping.

if numel(outputSize) ~= 2
    error('outputSize must be [rows cols].');
end

[rows, cols, channels] = size(distortedImage);
outRows = outputSize(1);
outCols = outputSize(2);

workImage = double(distortedImage);
registeredImage = zeros(outRows, outCols, channels);

TInv = inv(T);

for y = 1:outRows
    for x = 1:outCols
        srcCoord = TInv * [x; y; 1];
        srcX = srcCoord(1);
        srcY = srcCoord(2);

        if srcX >= 1 && srcY >= 1 && srcX <= cols && srcY <= rows
            x1 = floor(srcX);
            x2 = ceil(srcX);
            y1 = floor(srcY);
            y2 = ceil(srcY);

            x1 = max(1, min(cols, x1));
            x2 = max(1, min(cols, x2));
            y1 = max(1, min(rows, y1));
            y2 = max(1, min(rows, y2));

            a = srcX - x1;
            b = srcY - y1;

            for c = 1:channels
                if x1 == x2 && y1 == y2
                    registeredImage(y, x, c) = workImage(y1, x1, c);
                else
                    q11 = workImage(y1, x1, c);
                    q21 = workImage(y1, x2, c);
                    q12 = workImage(y2, x1, c);
                    q22 = workImage(y2, x2, c);

                    registeredImage(y, x, c) = (1 - a) * (1 - b) * q11 + ...
                        a * (1 - b) * q21 + ...
                        (1 - a) * b * q12 + ...
                        a * b * q22;
                end
            end
        end
    end
end

if isinteger(distortedImage)
    registeredImage = cast(round(registeredImage), class(distortedImage));
else
    registeredImage = cast(registeredImage, class(distortedImage));
end

if channels == 1
    registeredImage = registeredImage(:, :, 1);
end
end
