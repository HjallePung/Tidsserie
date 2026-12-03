function modelinit = aaPopModel(model, nA, nC)

    arguments
        model
        nA (1,1) double {mustBeInteger, mustBeNonnegative}
        nC (1,1) double {mustBeInteger, mustBeNonnegative}
    end

    % Check that parameter uncertainties are available
    [~, sd] = getpvec(model, 'free');

    if isempty(sd)
        error('The input model must be estimated before popping.');
    end

    % Extract coefficients and standard deviations
    [A,~,C,~,~,dA,~,dC] = polydata(model);

    freeA = model.Structure.A.Free;
    freeC = model.Structure.C.Free;

    % Pop parameters
    [A, freeA] = popPolynomial(A, dA, freeA, nA, 'a');
    [C, freeC] = popPolynomial(C, dC, freeC, nC, 'c');

    % Construct new model
    modelinit = idpoly(A, [], C, 'Ts', model.Ts);

    modelinit.Structure.A.Free = freeA;
    modelinit.Structure.C.Free = freeC;

    fprintf('\nNew model: ARMA(%d,%d)\n', ...
        length(A)-1, length(C)-1);

    fprintf('Free A parameters: %d\n', sum(freeA));
    fprintf('Free C parameters: %d\n', sum(freeC));

end


function [P, free] = popPolynomial(P, dP, free, nPop, name)

    P = P(:).';
    dP = dP(:).';
    free = logical(free(:).');

    % Never remove the leading coefficient
    free(1) = false;

    % Identify free parameters
    idx = find(free);

    if nPop > numel(idx)
        error('Cannot pop %d parameters from polynomial %s.', ...
            nPop, upper(name));
    end

    if nPop > 0

        % Rank parameters by significance
        Z = abs(P(idx))./dP(idx);

        [~, order] = sort(Z, 'ascend');

        % Remove the least significant parameters
        for i = 1:nPop

            j = idx(order(i));

            fprintf('Popped %s%d (Z = %.4f)\n', ...
                name, j-1, Z(order(i)));

            P(j) = 0;
            free(j) = false;

        end
    end

    % Remove trailing fixed zeros
    last = find(P ~= 0 | free, 1, 'last');

    P = P(1:last);
    free = free(1:last);

end