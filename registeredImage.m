function outImage = registeredImage(distortedImage, T, outputSize)
%REGISTEREDIMAGE Compatibility wrapper for older calls.
outImage = applyAffineTransform(distortedImage, T, outputSize);
end
