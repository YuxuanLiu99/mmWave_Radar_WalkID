function check_if_see_object(recording_path)
S = load(recording_path);

% 先看 Rx1；数据维度为 [chirp, sample, frame]
x = double(squeeze(S.raw_data(1,:,:,:)));
[Nc, Ns, Nt] = size(x);

range_power = zeros(Ns/2, Nt);
range_fft_all = zeros(Nc, Ns/2, Nt);

for t = 1:Nt
    frame = x(:,:,t);
    frame = frame - mean(frame, 2);  % 每个 chirp 去直流

    X = fft(frame .* hann(Ns, 'periodic').', Ns, 2);
    X = X(:, 1:Ns/2);

    range_fft_all(:,:,t) = X;
    range_power(:,t) = mean(abs(X).^2, 1).';
end

% 减去各距离单元的时间中位数，让移动目标更容易看见
moving_power = max(range_power - median(range_power, 2), 0);

figure;
imagesc(S.frame_time_s, 1:Ns/2, ...
    10*log10(moving_power/(max(moving_power(:))+eps) + eps));
axis xy;
colormap turbo;
colorbar;
clim([-40 0]);
xlabel('Time (s)');
ylabel('Range FFT bin');
title('Range–time map of moving reflections');
end
