function modelinit = aaReduceModel(T)

    % Keep only significant parameters
    T = T(T.Significant, :);

    % Initialize polynomials
    A = 1;
    C = 1;

    % Initialize free parameter masks
    freeA = false;
    freeC = false;

    for i = 1:height(T)

        name = char(T.Parameter(i));
        lag = str2double(name(2:end));
        value = T.Estimate(i);

        switch lower(name(1))

            case 'a'
                A(lag+1) = value;
                freeA(lag+1) = true;

            case 'c'
                C(lag+1) = value;
                freeC(lag+1) = true;

        end
    end

    % Create initial model
    modelinit = idpoly(A, [], C);

    % Specify free parameters
    if length(A) > 1
        modelinit.Structure.A.Free = freeA;
    end

    if length(C) > 1
        modelinit.Structure.C.Free = freeC;
    end

    fprintf('New model: ARMA(%d,%d) with %d free parameters.\n', ...
        length(A)-1, length(C)-1, sum(freeA)+sum(freeC));

end