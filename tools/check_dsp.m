% Independent FFT and two-level Haar reference for the two 64-sample inputs.
root = fullfile('results','eda');
s = jsondecode(fileread(fullfile(root,'first_second.json')));
X = [s.all(end-63:end), s.beacon(end-63:end)];
X = X - mean(X);
w = 0.5 - 0.5*cos(2*pi*(0:63)'/63);
spec = fft(w .* X);
A = (X(1:2:end,:) + X(2:2:end,:))/sqrt(2);
D1 = (X(1:2:end,:) - X(2:2:end,:))/sqrt(2);
D2 = (A(1:2:end,:) - A(2:2:end,:))/sqrt(2);
ratio = (sum(D1.^2) + sum(D2.^2)) ./ max(sum(X.^2),eps);
writematrix([real(spec);imag(spec);ratio],fullfile(root,'matlab.csv'))
disp(version)
