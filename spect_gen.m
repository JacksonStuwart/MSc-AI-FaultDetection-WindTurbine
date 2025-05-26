function [Y,f]=spect_gen(y,Fs)

%   [Y,f]=spect_gen(y,Fs)
%   this function pruduce signal spectrum
%   y  : input signal y(t)
%   Fs : Sampling frequency of y(t);
%   f  : output frequency vector
%   Y  : output spectrum vector of the time signal
%
%   Note: the fft is used!

T = 1/Fs;                     % Sample time
L = length(y);                % Length of signal

NFFT = 2^nextpow2(L); % Next power of 2 from length of y
Y = fft(y,NFFT)/L;
Y = 2*abs(Y(1:NFFT/2+1));
f = Fs/2*linspace(0,1,NFFT/2+1);

f=f'; Y=Y';

